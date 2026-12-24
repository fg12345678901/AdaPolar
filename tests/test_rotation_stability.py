"""Regression and mathematical-equivalence tests for rotated moment updates in AdaPolar."""

from __future__ import annotations

import copy
import math
from pathlib import Path
import subprocess
import types
import unittest

import torch
from torch import nn

from adapolar import (
    AdaPolar,
    _closed_form_dense_cov,
    _enforce_rotated_moment_realizability,
    _schur_carry_transport_blocks,
)


def _analytical_chi_bound(step: int, b1: float = 0.95, b2: float = 0.95, *, nesterov: bool = True) -> float:
    """Analytical Theorem 3.2 per-coordinate SNR ceiling `chi_{Omega,t} = max |m_rot|^2 / v_hat`."""
    c_prev = _closed_form_dense_cov(step - 1, b1, b2)
    b1_eff = (b1 * b1) if nesterov else b1
    bc1 = (1.0 - b1 ** (step + 1)) if nesterov else (1.0 - b1**step)
    bc2 = 1.0 - b2**step
    num_cs = ((b1_eff * b1_eff) / b2) * c_prev + ((1.0 - b1_eff) ** 2) / (1.0 - b2)
    return float(bc2 * num_cs / (bc1 * bc1))


class TestRotationNumericalStability(unittest.TestCase):
    def test_rank_deficient_token_sum_gradients_f1_and_f10(self) -> None:
        """Rank-1 / zero-init `loss.sum()` gradients (`5e4`..`2.5e5`) never trigger `ULP / eps` blowups."""
        # `max_blk` exercises:
        #   - 2048: single-block (`[100]`)
        #   - 25:   uniform multi-block (`[25, 25, 25, 25]`)
        #   - 48:   non-uniform multi-block fallback (`[34, 33, 33]`)
        for f_refresh in (1, 10):
            for nesterov in (True, False):
                for max_blk in (2048, 25, 48):
                    with self.subTest(f_refresh=f_refresh, nesterov=nesterov, max_blk=max_blk):
                        torch.manual_seed(100 + f_refresh * 7 + int(nesterov) * 3 + max_blk)
                        model = nn.ModuleDict(
                            {
                                "hidden_tall": nn.Linear(100, 160, bias=False),
                                "hidden_wide": nn.Linear(160, 100, bias=False),
                                "grouped_conv": nn.Conv2d(40, 40, kernel_size=5, padding=2, groups=2, bias=False),
                                "embed": nn.Embedding(128, 100),
                            }
                        )
                        opt = AdaPolar(
                            model,
                            lr=1.0,
                            weight_decay=0.0,
                            basis_refresh=f_refresh,
                            nesterov_2d=nesterov,
                            max_basis_block=max_blk,
                            io_max_basis_block=max_blk,
                            ddp_shard=False,
                            track_dual=False,
                        )
                        for step in range(1, 23):
                            scale = 5.0e4 if step % 2 == 1 else 2.5e5
                            for name, p in model.named_parameters():
                                if name.startswith("embed"):
                                    g = torch.zeros_like(p)
                                    g[(step * 7) % 110] = torch.randn(p.shape[1]) * scale
                                    if step >= 4:
                                        g[0] = torch.randn(p.shape[1]) * scale
                                    p.grad = g
                                else:
                                    mat = p.reshape(p.shape[0], -1)
                                    u = torch.randn(mat.shape[0], 1)
                                    v = torch.randn(1, mat.shape[1])
                                    p.grad = ((u @ v) * scale).reshape_as(p)

                            before = {k: v.detach().clone() for k, v in model.named_parameters()}
                            opt.step()
                            self.assertFalse(opt.last_step_skipped)

                            sqrt_chi = math.sqrt(_analytical_chi_bound(step, nesterov=nesterov))
                            for name, p in model.named_parameters():
                                self.assertTrue(torch.isfinite(p).all(), f"Non-finite weights in {name} at step {step}")
                                delta = (before[name] - p.detach()).float()
                                if name.startswith("embed"):
                                    # Unhit rows [110..127] must have exact zero update; active rows satisfy orthogonal-invariant row RMS <= sqrt(chi_t).
                                    self.assertEqual(float(delta[110:].abs().max().item()), 0.0)
                                    row_rms_max = float(delta[:110].pow(2).mean(dim=-1).sqrt().max().item())
                                    self.assertLessEqual(row_rms_max, sqrt_chi * 1.005, f"{name} step={step}")
                                else:
                                    mat_shape = p.reshape(p.shape[0], -1).shape
                                    aspect = max(1.0, math.sqrt(float(mat_shape[0]) / float(mat_shape[1])))
                                    rms = float(delta.pow(2).mean().sqrt().item())
                                    self.assertLessEqual(rms, aspect * sqrt_chi * 1.02, f"{name} step={step}")

    def test_bf16_and_fp32_simulated_nullspace_cancellation(self) -> None:
        """Direct BF16 and FP32 rotation kernel test across F=10 non-refresh and refresh steps."""
        torch.manual_seed(20261225)
        m_long, k = 128, 64
        b1, b2, eps = 0.95, 0.95, 1e-8
        cov_decay = (b1 * b1) / b2
        cov_alpha = ((1.0 - b1) ** 2) / (1.0 - b2)

        for rdt in (torch.float32, torch.bfloat16):
            for f_refresh in (1, 10):
                for nesterov in (True, False):
                    b1_eff = (b1 * b1) if nesterov else b1
                    exp_avg = torch.zeros(1, m_long, k, dtype=torch.float32)
                    v_rot = torch.zeros(1, m_long, k, dtype=torch.float32)
                    gram = torch.zeros(1, k, k, dtype=torch.float32)
                    axis = torch.eye(k, dtype=torch.float32).unsqueeze(0)
                    cov = 0.0

                    for step in range(1, 22):
                        u = torch.randn(1, m_long, 1)
                        v = torch.randn(1, 1, k)
                        y_g = (u @ v) * 4.0e4
                        gram = 0.95 * gram + 0.05 * (y_g.transpose(1, 2) @ y_g)
                        if step == 1 or (step - 1) % f_refresh == 0:
                            q_new, r_new = torch.linalg.qr(gram.double() @ axis.double() + 1e-6 * axis.double())
                            signs = torch.where(r_new.diagonal(dim1=-2, dim2=-1) >= 0.0, 1.0, -1.0).unsqueeze(-2)
                            axis_new = (q_new * signs).float()
                            if step > 1:
                                v_rot = _schur_carry_transport_blocks(
                                    exp_avg, v_rot, axis, axis_new, cov, ieee_fp32=False, rot_dtype=rdt
                                )
                            axis = axis_new

                        ax_r = axis.to(rdt)
                        g_rot = torch.bmm(y_g.to(rdt), ax_r).float()
                        bc1 = (1.0 - b1 ** (step + 1)) if nesterov else (1.0 - b1**step)
                        bc2 = 1.0 - b2**step
                        if step > 1:
                            m_prev_rot = torch.bmm(exp_avg.to(rdt), ax_r).float()
                            _enforce_rotated_moment_realizability(v_rot, m_prev_rot, cov)
                            m_rot = m_prev_rot.mul_(b1_eff).add_(g_rot, alpha=1.0 - b1_eff).div_(bc1)
                        else:
                            m_rot = g_rot.clone()

                        exp_avg.lerp_(y_g, 1.0 - b1)
                        cov = cov_decay * cov + cov_alpha
                        v_rot.mul_(b2).addcmul_(g_rot, g_rot, value=1.0 - b2)
                        x_snr = m_rot / ((v_rot / bc2).sqrt() + eps)

                        max_x = float(x_snr.abs().max().item())
                        bound = math.sqrt(_analytical_chi_bound(step, b1, b2, nesterov=nesterov))
                        self.assertLessEqual(
                            max_x,
                            bound * 1.002,
                            f"rdt={rdt} F={f_refresh} nesterov={nesterov} step={step}: max|x|={max_x} > {bound}",
                        )

    def test_fp64_exact_arithmetic_equivalence_and_fast_vs_fallback_parity(self) -> None:
        """In FP64 on full-rank gradients, rotated-space combination matches fallback and checkpoint resume to <1e-12."""
        for nesterov in (True, False):
            torch.manual_seed(77 + int(nesterov))
            m_fast = nn.Sequential(nn.Linear(24, 40, bias=True), nn.Embedding(32, 24)).double()
            m_fall = copy.deepcopy(m_fast)
            opt_fast = AdaPolar(
                m_fast,
                lr=3e-3,
                basis_refresh=4,
                nesterov_2d=nesterov,
                max_basis_block=12,
                io_max_basis_block=12,
                ddp_shard=False,
            )
            opt_fall = AdaPolar(
                m_fall,
                lr=3e-3,
                basis_refresh=4,
                nesterov_2d=nesterov,
                max_basis_block=12,
                io_max_basis_block=12,
                max_polar_block=24,
                gram_fused_polar=False,
                ddp_shard=False,
            )
            for step in range(1, 13):
                g0_w = torch.randn_like(m_fast[0].weight)
                g0_b = torch.randn_like(m_fast[0].bias)
                g1_w = torch.zeros_like(m_fast[1].weight)
                idx_rows = torch.tensor([(step * 3 + j) % 24 for j in range(5)], dtype=torch.long)
                g1_w[idx_rows] = torch.randn(5, 24, dtype=torch.float64)

                m_fast[0].weight.grad = g0_w.clone()
                m_fast[0].bias.grad = g0_b.clone()
                m_fast[1].weight.grad = g1_w.clone()

                m_fall[0].weight.grad = g0_w.clone()
                m_fall[0].bias.grad = g0_b.clone()
                m_fall[1].weight.grad = g1_w.clone()

                if step == 1:
                    opt_fall._ensure_execution_plan(list(m_fall.parameters()), False, 1, 0)
                    opt_fall._mat_banks.clear()
                    opt_fall._fallback_items.clear()
                    for p_f in m_fall.parameters():
                        topo_f = opt_fall._topology[id(p_f)]
                        if topo_f["kind"] != "vector":
                            st_f = opt_fall.state[p_f]
                            st_f.setdefault("_dense_cov", 0.0)
                            opt_fall._fallback_items.append((0, p_f, st_f, topo_f, bool(topo_f["has_wd"])))

                opt_fast.step()
                opt_fall.step()

                if step == 6:
                    sd = opt_fast.state_dict(cpu_offload=True)
                    m_res = copy.deepcopy(m_fast)
                    opt_res = AdaPolar(
                        m_res,
                        lr=3e-3,
                        basis_refresh=4,
                        nesterov_2d=nesterov,
                        max_basis_block=12,
                        io_max_basis_block=12,
                        ddp_shard=False,
                    )
                    opt_res.load_state_dict(sd)
                    m_fast, opt_fast = m_res, opt_res

            for (n1, p1), (_n2, p2) in zip(m_fast.named_parameters(), m_fall.named_parameters()):
                diff = float((p1 - p2).abs().max().item())
                self.assertLess(diff, 1e-12, f"Fast vs fallback drift on {n1} (nesterov={nesterov}): {diff}")

    def test_fp64_parity_against_v1_0_0_paper_tag_on_full_rank_gradients(self) -> None:
        """On full-rank FP64 gradients, new implementation matches tagged `v1.0.0-paper` to <1e-12."""
        repo_root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [
                "git",
                f"-c",
                f"safe.directory={repo_root.as_posix()}",
                "-C",
                str(repo_root),
                "show",
                "v1.0.0-paper:adapolar.py",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            self.skipTest("v1.0.0-paper git tag not available in environment")

        legacy_mod = types.ModuleType("adapolar_v1_paper")
        exec(compile(proc.stdout, "v1.0.0-paper:adapolar.py", "exec"), legacy_mod.__dict__)
        LegacyAdaPolar = legacy_mod.AdaPolar

        for nesterov in (True, False):
            torch.manual_seed(2026 + int(nesterov))
            m_new = nn.Sequential(
                nn.Embedding(32, 16),
                nn.Linear(16, 24, bias=True),
                nn.Conv2d(12, 12, kernel_size=3, padding=1, groups=2, bias=False),
                nn.Linear(12, 32, bias=False),
            ).double()
            m_old = copy.deepcopy(m_new)
            opt_new = AdaPolar(m_new, lr=3e-3, basis_refresh=5, nesterov_2d=nesterov, ddp_shard=False)
            opt_old = LegacyAdaPolar(m_old, lr=3e-3, basis_refresh=5, nesterov_2d=nesterov, ddp_shard=False)

            for step in range(1, 17):
                for p_n, p_o in zip(m_new.parameters(), m_old.parameters()):
                    if p_n.shape == (32, 16):
                        g = torch.zeros_like(p_n)
                        g[:28] = torch.randn(28, 16, dtype=torch.float64)
                    else:
                        g = torch.randn_like(p_n)
                    p_n.grad = g.clone()
                    p_o.grad = g.clone()
                opt_new.step()
                opt_old.step()

            for (name, p_n), (_n2, p_o) in zip(m_new.named_parameters(), m_old.named_parameters()):
                diff = float((p_n - p_o).abs().max().item())
                self.assertLess(diff, 1e-12, f"FP64 full-rank parity vs v1.0.0-paper on {name}: {diff}")
            with opt_new.average_parameters(), opt_old.average_parameters():
                for (name, p_n), (_n2, p_o) in zip(m_new.named_parameters(), m_old.named_parameters()):
                    diff_ema = float((p_n - p_o).abs().max().item())
                    self.assertLess(diff_ema, 1e-12, f"FP64 EMA parity vs v1.0.0-paper on {name}: {diff_ema}")


if __name__ == "__main__":
    unittest.main()
