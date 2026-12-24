r"""
AdaPolar — Standalone Single-File Production Spatial Optimizer (`adapolar.py`).

Pure-spatial matrix optimizer combining:
  1. Spatiotemporal Moment Realizability & Guarded Schur-Complement Transport (`carry`):
     Maintains raw-coordinate first moment `E_t` and short-axis eigenbasis second moment `V_t`,
     transporting `V_{t-1}` across every `F = 10` basis refresh `O = Q_old^T Q_new` via
       `V_new = (E_{t-1} Q_new)^{\odot 2} / C_{t-1} + (V_{t-1} - (E_{t-1} Q_old)^{\odot 2} / C_{t-1})_+ (O^{\odot 2})`,
     preserving the joint 2x2 Gram PSD Schur envelope and machine-precision single-hit sparse vocabulary
     bounds (`0` rare-token refresh amplification; finite-precision variance floors guard BF16 rotations).
  2. Short-Axis Whitening + Adaptive Directional SNR Damping (`delta_t`) + 2-GEMM `Monotone-S8` Polar Kernel:
     Decouples coordinate scale from cross-batch directional reliability in 2 tall `BF16` GEMMs + `FP32` `k x k`
     polynomial accumulation (`kappa(H_5) <= 2309.21`), with IEEE FP32 orthogonality verification (`0%` false
     TF32 Householder QR fallback on TensorCore GPUs).
  3. Single-LR Drop-In Universality (`import torch` only — zero external dependencies):
     Handles 2D Linear / LoRA factors, dense-gradient Embedding / Lookup tables, high-fanout Heads, 3D/4D Convolutions
     (including depthwise/grouped convolutions), and 1D Norms/Biases under one base learning rate,
     compatible out-of-the-box with any `torch.optim.lr_scheduler` and optional `PowerDualEMA`.

Standard Usage:
    from adapolar import AdaPolar

    optimizer = AdaPolar(model, lr=3e-3, weight_decay=0.1, bias_lr_mult=0.2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=3e-4)

    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        loss = model(batch)
        loss.backward()
        optimizer.step()
        scheduler.step()

    with optimizer.average_parameters():  # or `with optimizer.eval_mode():`
        eval_metrics = evaluate(model)
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager, ExitStack
import math
import struct
import os
from typing import Any, Callable, Iterable
import warnings

import torch
from torch import nn
from torch.nn.modules.conv import _ConvNd, _ConvTransposeNd
from torch.optim import Optimizer

__all__ = ["AdaPolar", "PowerDualEMA"]

_disable_dynamo = getattr(torch, "_disable_dynamo", lambda fn: fn)

GRAM_BETA: float = 0.95
BASIS_REFRESH: int = 10
MAX_BASIS_BLOCK: int = 2048
MAX_POLAR_BLOCK: int = 2048
MAX_FAST_SUBBATCH_ELEMS: int = 67_108_864
DUAL_EMA_CAST_CHUNK_BYTES: int = 67_108_864
_VALID_MODES: tuple[str, ...] = ("pretrain", "finetune")
_VALID_POLAR_KERNELS: tuple[str, ...] = ("monotone_s8", "legacy_ns5", "ns5")
_VALID_SPECTRAL_MODES: tuple[str, ...] = ("static", "dyad_snr", "temp_homotopy", "ang_homotopy")
_VALID_RIEMANN_MODES: tuple[str, ...] = ("none", "hidden", "all2d")
_VALID_ASPECT_MODES: tuple[str, ...] = ("frob", "sym_spectral", "rms_induced")
_VALID_ROLES: tuple[str, ...] = ("auto", "hidden", "embed", "head", "lookup", "vector")
MONOTONE_S8_COEFFS: tuple[tuple[float, float, float], ...] = (
    (2.25, -2.5, 1.25),
    (2.25, -2.5, 1.25),
    (2.25, -2.5, 1.25),
    (2.25, -2.5, 1.25),
    (1.875, -1.25, 0.375),
)
_IS_HPCC: bool = os.path.isdir("/opt/hpcc")


def _tensor_list_l2_norms_f32(tensors: list[torch.Tensor]) -> list[torch.Tensor]:
    if not tensors:
        return []
    if _IS_HPCC:
        return [t.float().square().sum().clamp_min(0.0).sqrt() for t in tensors]
    first_dt = tensors[0].dtype
    if all(t.dtype == first_dt for t in tensors):
        if first_dt == torch.float64:
            return [n.float() for n in torch._foreach_norm(tensors)]
        return list(torch._foreach_norm(tensors, dtype=torch.float32))
    out: list[torch.Tensor | None] = [None] * len(tensors)
    by_dt: dict[torch.dtype, list[int]] = defaultdict(list)
    for idx, t in enumerate(tensors):
        by_dt[t.dtype].append(idx)
    for dt, idxs in by_dt.items():
        sub = [tensors[i] for i in idxs]
        norms = [n.float() for n in torch._foreach_norm(sub)] if dt == torch.float64 else list(torch._foreach_norm(sub, dtype=torch.float32))
        for i, n in zip(idxs, norms, strict=True):
            out[i] = n
    return [n for n in out if n is not None]


def _default_scalar(x: float) -> float:
    # torch.where(bool_mask, x, 1.) uses the default float dtype even for FP64 parameters.
    return struct.unpack("f", struct.pack("f", x))[0] if torch.get_default_dtype() == torch.float32 else x


def _wd_factor(lr: float, wd: float, dtype: torch.dtype) -> float:
    # Match float32 tensor rounding in the original 1 - lr * wd * fin_mask.
    prod = lr * wd
    if dtype == torch.float32:
        prod = struct.unpack("f", struct.pack("f", prod))[0]
    return 1.0 - prod


def _broadcast_packs(tensors, target_bytes):
    """Partition a single owner/device/dtype list. Never fragment an individual tensor."""
    if target_bytes is None:
        yield tensors
        return
    pack, used = [], 0
    for t in tensors:
        size = t.numel() * t.element_size()
        if pack and used + size > target_bytes:
            yield pack
            pack, used = [], 0
        pack.append(t)
        used += size
    if pack:
        yield pack


def _state_dtype(p: torch.Tensor) -> torch.dtype:
    return torch.float32 if p.dtype in (torch.float16, torch.bfloat16) else p.dtype


def _polar_compute_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.float16
    return torch.bfloat16


def _rotation_compute_dtype(device: torch.device, fallback_dtype: torch.dtype, use_bf16: bool) -> torch.dtype:
    if (not use_bf16) or fallback_dtype == torch.float64:
        return fallback_dtype
    if _polar_compute_dtype(device) == torch.bfloat16 and device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return fallback_dtype


def _safe_frobenius_norm(t: torch.Tensor) -> torch.Tensor:
    tf = t.float()
    tmax = tf.abs().max()
    ok = (tmax > 0.0) & torch.isfinite(tmax)
    scaled = torch.where(ok, tf / tmax.clamp(min=1e-38), 0.0)
    nrm = scaled.square().sum().sqrt() if _IS_HPCC else scaled.norm()
    return torch.where(ok, nrm * tmax, 0.0)


def _safe_frobenius_norm_batched(t: torch.Tensor) -> torch.Tensor:
    tf = t.float()
    tmax = tf.abs().amax(dim=(-2, -1), keepdim=True)
    ok = (tmax > 0.0) & torch.isfinite(tmax)
    scaled = torch.where(ok, tf / tmax.clamp(min=1e-38), 0.0)
    nrm = (
        scaled.square().sum(dim=(-2, -1), keepdim=True).sqrt()
        if _IS_HPCC
        else torch.linalg.vector_norm(scaled, dim=(-2, -1), keepdim=True)
    )
    return torch.where(ok, nrm * tmax, 0.0)


def _partition_short_dim(k: int, max_block: int) -> list[int]:
    if k <= max_block:
        return [k]
    n_blocks = math.ceil(k / max_block)
    base = k // n_blocks
    rem = k % n_blocks
    return [base + (1 if i < rem else 0) for i in range(n_blocks)]


def _closed_form_dense_cov(steps: int, b1: float, b2: float) -> float:
    """Exact historical coverage `C_t = sum_{j=1}^t a_j^2 / p_j` for dense active rows."""
    if steps <= 0:
        return 0.0
    alpha = ((1.0 - b1) ** 2) / max(1e-15, 1.0 - b2)
    q = (b1 * b1) / max(1e-15, b2)
    if abs(1.0 - q) < 1e-12:
        return float(alpha * float(steps))
    if q > 1.0 and float(steps) * math.log(q) >= 709.0:
        return float("inf")
    return float(alpha * (1.0 - (q ** int(steps))) / (1.0 - q))


@torch.no_grad()
def _schur_carry_transport_blocks(
    m_raw_blk: torch.Tensor,
    v_old_blk: torch.Tensor,
    ax_old: torch.Tensor,
    ax_new: torch.Tensor,
    cov_prev: float | torch.Tensor,
    *,
    ieee_fp32: bool = False,
    rot_dtype: torch.dtype | None = None,
    rho_roundoff: float = 4e-12,
) -> torch.Tensor:
    """Guarded blockwise Schur-complement second-moment transport `Q_old -> Q_new` (`low-memory + BF16/FP64/Inf safe`)."""
    if (not torch.is_tensor(cov_prev)) and float(cov_prev) <= 0.0:
        return v_old_blk.clone()

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    if ieee_fp32 and m_raw_blk.is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        work_dt = torch.float64 if v_old_blk.dtype == torch.float64 else torch.float32
        eff_rdt = work_dt if (ieee_fp32 or rot_dtype is None) else rot_dtype
        if work_dt == torch.float64 and eff_rdt == torch.float32:
            eff_rdt = torch.float64
        low_prec_rot = eff_rdt in (torch.bfloat16, torch.float16)
        vf = v_old_blk.to(work_dt)

        if low_prec_rot:
            mr = m_raw_blk.to(eff_rdt)
            qo_r = ax_old.to(eff_rdt)
            qn_r = ax_new.to(eff_rdt)
            o_sq = torch.bmm(qo_r.float().transpose(1, 2), qn_r.float()).square_()
            m_old = torch.bmm(mr, qo_r).float()
            del qo_r
        else:
            mf = m_raw_blk.to(work_dt)
            qo = ax_old.to(work_dt)
            qn = ax_new.to(work_dt)
            o_sq = torch.bmm(qo.transpose(1, 2), qn).square_()
            m_old = torch.bmm(mf, qo)
            del qo

        if torch.is_tensor(cov_prev):
            cv = cov_prev.to(work_dt)
            active = (cv > 0.0) & torch.isfinite(cv)
            den = torch.where(active, cv, torch.ones_like(cv))
            m_old_safe = torch.where(active, m_old, torch.zeros_like(m_old))
            del m_old
            m_old_sq_c = m_old_safe.square_().div_(den)
            rem = (vf - m_old_sq_c).clamp_min_(0.0)
            del m_old_sq_c, m_old_safe
            v_new = torch.bmm(rem, o_sq)
            del rem, o_sq
            m_new = torch.bmm(mr, qn_r).float() if low_prec_rot else torch.bmm(mf, qn)
            m_new_safe = torch.where(active, m_new, torch.zeros_like(m_new))
            del m_new
            m_new_sq_c: torch.Tensor | None = m_new_safe.square_().div_(den)
            del den, active, cv, m_new_safe
        elif math.isinf(float(cov_prev)):
            del m_old
            v_new = torch.bmm(vf.clamp_min(0.0), o_sq)
            del o_sq
            m_new_sq_c = None
        else:
            inv_c = 1.0 / max(float(cov_prev), 1e-30)
            m_old.square_().mul_(inv_c)
            rem = (vf - m_old).clamp_min_(0.0)
            del m_old
            v_new = torch.bmm(rem, o_sq)
            del rem, o_sq
            m_new = torch.bmm(mr, qn_r).float() if low_prec_rot else torch.bmm(mf, qn)
            m_new_sq_c = m_new.square_().mul_(inv_c)

        if m_new_sq_c is not None:
            m_energy_c = m_new_sq_c.sum(dim=-1, keepdim=True) if low_prec_rot else None
            v_new.add_(m_new_sq_c)
            del m_new_sq_c
            if low_prec_rot and m_energy_c is not None:
                # Roundoff guard. It may inflate the trace on highly concentrated rows.
                # prevents >10,000x `0/eps` blowup when an orthogonal column cancels in FP32 but has BF16 ULP residual
                eps_rot_sq = (2.0 ** -14) if eff_rdt == torch.bfloat16 else (2.0 ** -20)
                v_new = torch.maximum(v_new, m_energy_c.mul_(eps_rot_sq))
                del m_energy_c
        if rho_roundoff > 0.0:
            v_new.add_(v_new.mean(dim=-1, keepdim=True), alpha=float(rho_roundoff))
        return v_new.to(dtype=v_old_blk.dtype)
    finally:
        if ieee_fp32 and m_raw_blk.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@torch.no_grad()
def _enforce_rotated_moment_realizability(
    v_rot_blk: torch.Tensor,
    m_prev_rot_blk: torch.Tensor,
    cov_prev: float | torch.Tensor,
    *,
    nb: int = 1,
    bsz: int = 0,
) -> None:
    """Enforce Theorem 3.2's rotated moment realizability floor `V_{t-1} >= (E_{t-1} Q_t)^2 / C_{t-1}` in place."""
    min_c = 1e-300 if v_rot_blk.dtype == torch.float64 else 1e-36
    if torch.is_tensor(cov_prev):
        cv = cov_prev.to(dtype=v_rot_blk.dtype)
        active = (cv > min_c) & torch.isfinite(cv)
        inv_sqrt_c = torch.where(active, cv.clamp_min(min_c).rsqrt(), torch.zeros_like(cv))
        if nb == 1:
            coh_floor = torch.mul(m_prev_rot_blk, inv_sqrt_c).square_()
        else:
            b_cnt, m_l, k_tot = m_prev_rot_blk.shape
            inv_b = inv_sqrt_c.reshape(b_cnt, nb, m_l, 1).permute(0, 2, 1, 3)
            coh_floor = m_prev_rot_blk.reshape(b_cnt, m_l, nb, bsz).mul(inv_b).square_().reshape(b_cnt, m_l, k_tot)
    else:
        c_f = float(cov_prev)
        if (not math.isfinite(c_f)) or c_f <= min_c:
            return
        inv_sqrt_c_f = 1.0 / math.sqrt(c_f)
        coh_floor = torch.mul(m_prev_rot_blk, inv_sqrt_c_f).square_()
    coh_floor.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
    torch.maximum(v_rot_blk, coh_floor, out=v_rot_blk)


@torch.no_grad()
def _qr_axes_only(gram: torch.Tensor, prev_axis: torch.Tensor, *, allow_gpu_scholqr2: bool = True, ieee_qr_check: bool = True) -> torch.Tensor:
    """Scale-invariant coalesced sorted subspace iteration + FP64 2-pass Shifted Cholesky-QR2 (with Householder fallback)."""
    bsz, b, _ = gram.shape
    out_q_dt = torch.float64 if prev_axis.dtype == torch.float64 else torch.float32
    g_work = (gram if gram.dtype == torch.float64 else gram.float()) if out_q_dt == torch.float32 else gram.double()
    sym_raw = 0.5 * (g_work + g_work.transpose(-1, -2))
    tr_raw = sym_raw.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    normal_scale = (tr_raw > 1e-20) & (tr_raw < 1e30) & torch.isfinite(tr_raw)
    g_max = g_work.abs().amax(dim=(-2, -1), keepdim=True)
    has_g = (g_max.reshape(bsz) > 0.0) & torch.isfinite(g_max.reshape(bsz))
    tiny_g = torch.finfo(g_work.dtype).tiny
    g_scaled = torch.where(has_g.view(bsz, 1, 1), g_work / g_max.clamp_min(tiny_g), torch.zeros_like(g_work))
    sym_sc = 0.5 * (g_scaled + g_scaled.transpose(-1, -2))
    tr_sc = sym_sc.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    sym = torch.where(normal_scale.view(bsz, 1, 1), sym_raw, sym_sc)
    tr = torch.where(normal_scale, tr_raw, tr_sc)
    active = normal_scale | (has_g & (tr_sc > 1e-30) & torch.isfinite(tr_sc))

    mean_eig = (tr / float(b)).clamp(min=1e-30).view(bsz, 1, 1)
    sym_norm = torch.where(active.view(bsz, 1, 1), sym / mean_eig, torch.zeros_like(sym))
    prev_f = prev_axis.to(out_q_dt)
    prod = torch.bmm(sym_norm, prev_f) + 1e-6 * prev_f

    strengths = (prev_f * prod).sum(dim=-2)
    order = strengths.argsort(dim=-1, descending=True, stable=True)
    prod_ord = torch.gather(prod, dim=-1, index=order.unsqueeze(1).expand(bsz, b, b))

    use_cpu_fp64 = _IS_HPCC or (not gram.is_cuda)
    try:
        if (not allow_gpu_scholqr2) or b <= 64:
            work = prod_ord.to(device="cpu", dtype=torch.float64) if _IS_HPCC else prod_ord
            q_raw, r_raw = torch.linalg.qr(work)
            signs = torch.where(r_raw.diagonal(dim1=-2, dim2=-1) >= 0.0, 1.0, -1.0).unsqueeze(-2)
            q_new = (q_raw * signs).to(device=gram.device, dtype=out_q_dt)
            valid = active & torch.isfinite(q_new).all(dim=(-2, -1))
        elif use_cpu_fp64:
            pd_cpu = prod_ord.to(device="cpu", dtype=torch.float64)
            act_cpu = active.to(device="cpu")
            if b <= 96:
                q_cpu, r_cpu = torch.linalg.qr(pd_cpu)
                signs = torch.where(r_cpu.diagonal(dim1=-2, dim2=-1) >= 0.0, 1.0, -1.0).unsqueeze(-2)
                q_new_cpu = (q_cpu * signs).to(out_q_dt)
            else:
                q_new_cpu = torch.empty((bsz, b, b), device="cpu", dtype=out_q_dt)
                inf_mask = torch.zeros((bsz,), device="cpu", dtype=torch.bool)
                for qs in range(0, bsz, 12):
                    qe = min(bsz, qs + 12)
                    pd = pd_cpu[qs:qe]
                    s1 = torch.bmm(pd.transpose(-1, -2), pd)
                    tr1 = s1.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True)
                    s1.diagonal(dim1=-2, dim2=-1).add_((1e-13 * tr1 / float(b)).clamp(min=1e-13))
                    l1, inf1 = torch.linalg.cholesky_ex(s1)
                    q1 = torch.linalg.solve_triangular(l1.transpose(-1, -2).contiguous(), pd, upper=True, left=False)
                    s2 = torch.bmm(q1.transpose(-1, -2), q1)
                    s2.diagonal(dim1=-2, dim2=-1).add_(1e-14)
                    l2, inf2 = torch.linalg.cholesky_ex(s2)
                    q_new_cpu[qs:qe] = torch.linalg.solve_triangular(
                        l2.transpose(-1, -2).contiguous(), q1, upper=True, left=False
                    ).to(out_q_dt)
                    inf_mask[qs:qe] = (inf1 != 0) | (inf2 != 0)
                qtq_chk = torch.bmm(q_new_cpu.transpose(-1, -2), q_new_cpu)
                qtq_chk.diagonal(dim1=-2, dim2=-1).sub_(1.0)
                orth_max = qtq_chk.abs().amax(dim=(-2, -1))
                need_fb = act_cpu & (inf_mask | (~torch.isfinite(orth_max)) | (orth_max > 1e-5))
                if bool(need_fb.any()):
                    fb_idx = [idx_b for idx_b, flag in enumerate(need_fb.tolist()) if flag]
                    q_fb, r_fb = torch.linalg.qr(pd_cpu[fb_idx])
                    signs = torch.where(r_fb.diagonal(dim1=-2, dim2=-1) >= 0.0, 1.0, -1.0).unsqueeze(-2)
                    q_new_cpu[fb_idx] = (q_fb * signs).to(out_q_dt)
            q_new = q_new_cpu.to(device=gram.device)
            valid = active & torch.isfinite(q_new).all(dim=(-2, -1))
        else:
            q_new = torch.empty_like(prod_ord)
            inf_mask = torch.zeros((bsz,), device=gram.device, dtype=torch.bool)
            for qs in range(0, bsz, 12):
                qe = min(bsz, qs + 12)
                pd = prod_ord[qs:qe].double()
                s1 = torch.bmm(pd.transpose(-1, -2), pd)
                tr1 = s1.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True)
                s1.diagonal(dim1=-2, dim2=-1).add_((1e-13 * tr1 / float(b)).clamp(min=1e-13))
                l1, inf1 = torch.linalg.cholesky_ex(s1)
                q1 = torch.linalg.solve_triangular(l1.transpose(-1, -2).contiguous(), pd, upper=True, left=False)
                s2 = torch.bmm(q1.transpose(-1, -2), q1)
                s2.diagonal(dim1=-2, dim2=-1).add_(1e-14)
                l2, inf2 = torch.linalg.cholesky_ex(s2)
                q_new[qs:qe] = torch.linalg.solve_triangular(
                    l2.transpose(-1, -2).contiguous(), q1, upper=True, left=False
                ).to(out_q_dt)
                inf_mask[qs:qe] = (inf1 != 0) | (inf2 != 0)
            # A 1e-5 guard must not measure the rounding error of TF32 input conversion.
            was_tf32 = torch.backends.cuda.matmul.allow_tf32
            strict_check = ieee_qr_check and was_tf32 and q_new.dtype == torch.float32
            try:
                if strict_check:
                    torch.backends.cuda.matmul.allow_tf32 = False
                qtq_chk = torch.bmm(q_new.transpose(-1, -2), q_new)
            finally:
                if strict_check:
                    torch.backends.cuda.matmul.allow_tf32 = was_tf32
            qtq_chk.diagonal(dim1=-2, dim2=-1).sub_(1.0)
            orth_max = qtq_chk.abs().amax(dim=(-2, -1))
            need_fb = active & (inf_mask | (~torch.isfinite(orth_max)) | (orth_max > 1e-5))
            if bool(need_fb.any()):
                fb_idx = [idx_b for idx_b, flag in enumerate(need_fb.tolist()) if flag]
                q_fb, r_fb = torch.linalg.qr(prod_ord[fb_idx].double())
                signs = torch.where(r_fb.diagonal(dim1=-2, dim2=-1) >= 0.0, 1.0, -1.0).unsqueeze(-2)
                q_new = q_new.clone()
                q_new[fb_idx] = (q_fb * signs).to(out_q_dt)
            valid = active & torch.isfinite(q_new).all(dim=(-2, -1))
    except (torch.cuda.OutOfMemoryError, getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)):
        raise
    except RuntimeError as err:
        warnings.warn(f"QR backend failed ({err}); retrying with CPU FP64 Householder", RuntimeWarning)
        q64, r64 = torch.linalg.qr(prod_ord.to(device="cpu", dtype=torch.float64))
        signs = torch.where(r64.diagonal(dim1=-2, dim2=-1) >= 0, 1.0, -1.0)
        q_new = (q64 * signs.unsqueeze(-2)).to(device=gram.device, dtype=out_q_dt)
        valid = active & torch.isfinite(q_new).all(dim=(-2, -1))

    return torch.where(valid.view(bsz, 1, 1), q_new, prev_f).to(prev_axis.dtype)


def _prewhiten_and_homotopy(
    m_rot: torch.Tensor,
    v_rot: torch.Tensor,
    g_rot: torch.Tensor,
    rho_w_live: torch.Tensor | None,
    *,
    b2: float,
    inv_bc2: float,
    eps: float,
    alpha_fl: float,
    mid_k: int,
    k_float: float,
    c_noise_d: float,
    delta_pol: float,
    gamma_env: float,
    aspect_sc: float,
    spectral_mode: str,
    yg_fin: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """In-place buffer-reusing Stage-1 whitening + directional SNR homotopy (`consumes m_rot and g_rot`)."""
    if yg_fin is not None:
        v_rot.mul_(torch.where(yg_fin, b2, 1.0)).addcmul_(g_rot, g_rot, value=1.0 - b2)
    else:
        v_rot.mul_(_default_scalar(b2)).addcmul_(g_rot, g_rot, value=1.0 - b2)
    v_hat = torch.mul(v_rot, inv_bc2, out=g_rot)
    c_hat = v_hat.mean(dim=1, keepdim=True)
    v_denom = v_hat.sqrt_().add_(eps)

    x_snr = m_rot.div_(v_denom)
    if torch.are_deterministic_algorithms_enabled() and c_hat.is_cuda:
        c_med = c_hat.sort(dim=-1, stable=True).values[..., mid_k : mid_k + 1]
    else:
        c_med = c_hat.kthvalue(mid_k + 1, dim=-1, keepdim=True).values
    den_c = c_hat + alpha_fl * c_med
    tiny_c = torch.finfo(c_hat.dtype).tiny
    w_col = torch.where(den_c > 0.0, c_hat / den_c.clamp_min(tiny_c), torch.zeros_like(c_hat)).sqrt()
    y_safe = x_snr * w_col

    t_norm = _safe_frobenius_norm_batched(x_snr)
    if aspect_sc != 1.0:
        t_norm = t_norm * aspect_sc

    if spectral_mode in ("dyad_snr", "temp_homotopy", "ang_homotopy"):
        mean_x_sq = x_snr.float().square().mean(dim=(-2, -1))
        mean_wc_sq = w_col.float().square().mean(dim=(-2, -1))
        rho_noise = ((1.0 - mean_x_sq) / max(1e-12, 1.0 - c_noise_d)).clamp(min=0.05, max=1.0)
        lam_snr = torch.sqrt((c_noise_d * mean_wc_sq * rho_noise).clamp(min=1e-30))
        s_rms_y = (_safe_frobenius_norm_batched(y_safe).reshape(-1) / math.sqrt(k_float)).clamp(min=1e-30)
        d_snr = (lam_snr / s_rms_y).clamp(min=0.015, max=1.0)
        if spectral_mode == "dyad_snr":
            eff_delta = d_snr
        elif spectral_mode == "temp_homotopy":
            g_cl = max(0.0, min(1.0, gamma_env))
            eff_delta = d_snr + (delta_pol - d_snr).clamp(min=0.0) * g_cl
        else:
            assert rho_w_live is not None
            tau_ang = (gamma_env / rho_w_live.clamp(min=1.0)).clamp(min=0.0, max=1.0)
            eff_delta = d_snr + (delta_pol - d_snr).clamp(min=0.0) * tau_ang
    else:
        eff_delta = torch.full((m_rot.shape[0],), delta_pol, device=m_rot.device, dtype=torch.float32)

    return y_safe, t_norm, eff_delta


def _gram_coupled_basis_fused_polar(
    y_chunk: torch.Tensor,
    target_norm: torch.Tensor,
    axis_t_f32: torch.Tensor,
    delta: float | torch.Tensor = 0.12,
    polar_kernel: str = "monotone_s8",
) -> torch.Tensor:
    """2-GEMM BF16 + TF32 Gram-coupled & basis-fused Monotone-S8 damped polar operator (`nb == 1`, `m_long >= b_k`)."""
    bsz, _m_long, b_k = y_chunk.shape
    y_f = y_chunk.float()
    y_max = y_f.abs().amax(dim=(-2, -1), keepdim=True)
    has_y = (y_max > 0.0) & torch.isfinite(y_max)
    y_scaled = torch.where(has_y, y_f / y_max.clamp(min=1e-38), 0.0)
    del y_f
    y_unit_norm = (
        y_scaled.square().sum(dim=(-2, -1), keepdim=True).sqrt()
        if _IS_HPCC
        else torch.linalg.vector_norm(y_scaled, dim=(-2, -1), keepdim=True)
    ).clamp(min=1e-30)

    ns_dtype = _polar_compute_dtype(y_chunk.device)
    use_mono = polar_kernel == "monotone_s8"
    pre_boost = (float(b_k) ** 0.25) if use_mono else 1.0

    if torch.is_tensor(delta):
        d_vec = delta.float().expand(bsz).reshape(bsz, 1, 1)
    else:
        d_vec = torch.full((bsz, 1, 1), float(delta), device=y_chunk.device, dtype=torch.float32)

    aug_scale = torch.sqrt(1.0 + d_vec * d_vec) / pre_boost
    lam_sq = ((d_vec / (math.sqrt(float(b_k)) * aug_scale)).square()).reshape(bsz, 1)

    y_scaled.div_(y_unit_norm * aug_scale)
    a0_mat = y_scaled.transpose(1, 2).contiguous().to(ns_dtype)
    del y_scaled

    g0_bf16 = torch.bmm(a0_mat, a0_mat.transpose(1, 2))
    gf = g0_bf16.float()
    gf.diagonal(dim1=-2, dim2=-1).add_(lam_sq.expand(bsz, b_k))

    if use_mono:
        g_ns = gf.to(ns_dtype)
        p_sq = torch.bmm(g_ns, g_ns)
        s8_sq = _safe_frobenius_norm_batched(p_sq).sqrt()
        gersh_sq = gf.abs().sum(dim=-1).amax(dim=-1, keepdim=True).unsqueeze(-1)
        inv_b = torch.minimum(s8_sq, gersh_sq).clamp(min=1e-30).rsqrt()
        inv_b2 = inv_b * inv_b
        inv_b4 = inv_b2 * inv_b2

        c0_a, c0_b, c0_c = MONOTONE_S8_COEFFS[0]
        gf.mul_(inv_b2)
        m_acc = gf.mul(c0_b).add_(p_sq.float().mul_(c0_c * inv_b4))
        m_acc.diagonal(dim1=-2, dim2=-1).add_(c0_a)
        del g_ns, p_sq

        q_f = m_acc
        qg = torch.empty_like(gf)
        gf_next = torch.empty_like(gf)
        q_next = torch.empty_like(gf)
        m_next = torch.empty_like(gf)
        for a, b, cc in MONOTONE_S8_COEFFS[1:]:
            torch.bmm(q_f, gf, out=qg)
            torch.bmm(qg, q_f.transpose(1, 2), out=gf_next)
            gf, gf_next = gf_next, gf
            torch.baddbmm(gf, gf, gf, beta=b, alpha=cc, out=q_next)
            q_next.diagonal(dim1=-2, dim2=-1).add_(a)
            torch.bmm(q_next, m_acc, out=m_next)
            q_f = q_next
            m_acc, m_next = m_next, m_acc
    else:
        a, b, cc = (3.4445, -4.7750, 2.0315)
        q_f = torch.baddbmm(gf, gf, gf, beta=b, alpha=cc)
        q_f.diagonal(dim1=-2, dim2=-1).add_(a)
        m_acc = q_f.clone()
        qg = torch.empty_like(gf)
        gf_next = torch.empty_like(gf)
        q_next = torch.empty_like(gf)
        m_next = torch.empty_like(gf)
        for _ in range(4):
            torch.bmm(q_f, gf, out=qg)
            torch.bmm(qg, q_f.transpose(1, 2), out=gf_next)
            gf, gf_next = gf_next, gf
            torch.baddbmm(gf, gf, gf, beta=b, alpha=cc, out=q_next)
            q_next.diagonal(dim1=-2, dim2=-1).add_(a)
            torch.bmm(q_next, m_acc, out=m_next)
            q_f = q_next
            m_acc, m_next = m_next, m_acc

    f5 = torch.bmm(m_acc.transpose(1, 2), axis_t_f32.float()).to(ns_dtype)
    u_ori = torch.bmm(a0_mat.transpose(1, 2), f5).to(y_chunk.dtype)
    u_norm = (
        u_ori.float().square().sum(dim=(-2, -1), keepdim=True).sqrt()
        if _IS_HPCC
        else torch.linalg.vector_norm(u_ori.float(), dim=(-2, -1), keepdim=True)
    ).clamp(min=1e-30)
    t_f = target_norm.float().view(bsz, 1, 1)
    valid_t = (t_f > 0.0) & torch.isfinite(t_f)
    scale = torch.where(has_y & valid_t, t_f / u_norm, torch.zeros_like(t_f)).to(y_chunk.dtype)
    return u_ori.mul_(scale)


def _damped_polar_chunk_bf16(
    y_chunk: torch.Tensor,
    target_norm: torch.Tensor,
    delta: float | torch.Tensor = 0.12,
    polar_kernel: str = "monotone_s8",
) -> torch.Tensor:
    """Single-matrix fallback damped polar chunk (`nb > 1` or `_fallback_items`)."""
    ident = torch.eye(y_chunk.shape[1], device=y_chunk.device, dtype=torch.float32).unsqueeze(0)
    t_b = target_norm.reshape(1, 1, 1) if torch.is_tensor(target_norm) else torch.tensor([[[float(target_norm)]]], device=y_chunk.device)
    d_b = delta.reshape(1) if torch.is_tensor(delta) else float(delta)
    return _gram_coupled_basis_fused_polar(y_chunk.unsqueeze(0), t_b, ident, delta=d_b, polar_kernel=polar_kernel)[0]


def _damped_polar_batched_bf16(
    y_safe: torch.Tensor,
    target_norm: torch.Tensor,
    delta: float | torch.Tensor = 0.12,
    polar_kernel: str = "monotone_s8",
) -> torch.Tensor:
    """Batched damped polar without fused back-rotation (used when `nb > 1`)."""
    bsz, _m_long, k = y_safe.shape
    ident = torch.eye(k, device=y_safe.device, dtype=torch.float32).unsqueeze(0).expand(bsz, k, k)
    return _gram_coupled_basis_fused_polar(y_safe, target_norm, ident, delta=delta, polar_kernel=polar_kernel)


class PowerDualEMA:
    """Pre-grouped zero-allocation `_foreach` Dual EMA tracker (`with opt.average_parameters():` / `opt.eval_mode()`)."""

    def __init__(
        self,
        params: Iterable[torch.Tensor],
        p_ema: float = 16.0,
        h_max: float = 96.0,
        h_min: float = 8.0,
        geodesic_ema: bool = True,
    ):
        self._params: list[torch.Tensor] = list(params)
        self.buffers: list[torch.Tensor] = [p.detach().to(dtype=_state_dtype(p), copy=True) for p in self._params]
        self.p_ema = float(p_ema)
        self.h_max = float(h_max)
        self.h_min = float(h_min)
        self.alpha_min = 1.0 / max(1.0, float(h_max))
        self.geodesic_ema = bool(geodesic_ema)
        self.updates = 0
        self.last_w = 0.0
        self._swapped = False
        self._lowprec_backup: dict[int, torch.Tensor] = {}
        self._used_master: set[int] = set()
        self._noop_indices: set[int] = set()
        self._cached_plan_key: tuple | None = None
        self._cached_groups: list[tuple[list[torch.Tensor], list[torch.Tensor]]] = []
        self._cached_cast_chunks: list[tuple[torch.device, torch.dtype, list[torch.Tensor], list[torch.Tensor]]] = []

    def register_params(self, new_params: Iterable[torch.Tensor]):
        existing = {id(p) for p in self._params}
        for p in new_params:
            if id(p) not in existing:
                existing.add(id(p))
                self._params.append(p)
                self.buffers.append(p.detach().to(dtype=_state_dtype(p), copy=True))
        self._cached_plan_key = None

    def _ensure_fast_groups(self, state_lookup: dict | None):
        has_lu = state_lookup is not None
        srcs: list[torch.Tensor] = []
        sig_items: list[tuple] = []
        for i, p in enumerate(self._params):
            master = None if state_lookup is None else state_lookup.get(p, {}).get("master_param")
            src = master if master is not None else p.data
            srcs.append(src)
            sig_items.append((p.device, p.dtype, self.buffers[i].device, self.buffers[i].dtype, src.data_ptr(), src.dtype))
        key = (len(self._params), has_lu, tuple(sig_items))
        if self._cached_plan_key == key:
            return
        grouped: dict[tuple[torch.device, torch.dtype], tuple[list[torch.Tensor], list[torch.Tensor]]] = defaultdict(
            lambda: ([], [])
        )
        cast_by_dev_dt: dict[tuple[torch.device, torch.dtype], list[tuple[torch.Tensor, torch.Tensor]]] = defaultdict(list)
        for idx, p in enumerate(self._params):
            buf = self.buffers[idx]
            if buf.shape != p.shape:
                raise RuntimeError(
                    f"PowerDualEMA shape mismatch at slot {idx}: buffer {tuple(buf.shape)} vs param {tuple(p.shape)}."
                )
            if buf.device != p.device:
                buf = buf.to(device=p.device)
                self.buffers[idx] = buf
            src = srcs[idx]
            if src.device == buf.device and src.dtype == buf.dtype:
                b_list, s_list = grouped[(buf.device, buf.dtype)]
                b_list.append(buf)
                s_list.append(src)
            else:
                cast_by_dev_dt[(buf.device, buf.dtype)].append((buf, src))

        cast_chunks: list[tuple[torch.device, torch.dtype, list[torch.Tensor], list[torch.Tensor]]] = []
        for (b_dev, b_dt), pairs in cast_by_dev_dt.items():
            elem_sz = torch.empty((), dtype=b_dt).element_size()
            cur_b: list[torch.Tensor] = []
            cur_s: list[torch.Tensor] = []
            cur_bytes = 0
            for buf, src in pairs:
                t_bytes = buf.numel() * elem_sz
                if cur_b and (cur_bytes + t_bytes > DUAL_EMA_CAST_CHUNK_BYTES):
                    cast_chunks.append((b_dev, b_dt, cur_b, cur_s))
                    cur_b, cur_s, cur_bytes = [], [], 0
                cur_b.append(buf)
                cur_s.append(src)
                cur_bytes += t_bytes
            if cur_b:
                cast_chunks.append((b_dev, b_dt, cur_b, cur_s))

        self._cached_groups = list(grouped.values())
        self._cached_cast_chunks = cast_chunks
        self._cached_plan_key = key

    @torch.no_grad()
    def update(self, state_lookup: dict | None = None, *, gamma_env: float = 1.0):
        if self._swapped:
            raise RuntimeError("Cannot call PowerDualEMA.update() while EMA weights are swapped into model.")
        if not self._params:
            return
        self._ensure_fast_groups(state_lookup)
        self.updates += 1
        if self.geodesic_ema:
            g_clamped = max(0.0, min(1.0, float(gamma_env)))
            h_eff = self.h_min + (self.h_max - self.h_min) * min(1.0, math.sqrt(g_clamped / 0.25))
            alpha_floor_eff = 1.0 / max(1.0, h_eff)
        else:
            alpha_floor_eff = self.alpha_min
        w = (
            1.0
            if self.updates == 1
            else max(alpha_floor_eff, min(1.0, self.p_ema / (float(self.updates) + self.p_ema)))
        )
        self.last_w = float(w)
        for b_list, s_list in self._cached_groups:
            torch._foreach_lerp_(b_list, s_list, w)
        for b_dev, b_dt, b_chunk, s_chunk in self._cached_cast_chunks:
            cast_srcs = [s.to(device=b_dev, dtype=b_dt) for s in s_chunk]
            torch._foreach_lerp_(b_chunk, cast_srcs, w)
            del cast_srcs

    @torch.no_grad()
    def swap_in(self, state_lookup: dict | None = None):
        if self._swapped:
            return
        self._lowprec_backup.clear()
        self._used_master.clear()
        self._noop_indices.clear()
        swapped_count = 0
        try:
            for idx, p in enumerate(self._params):
                buf = self.buffers[idx]
                if buf.device != p.device:
                    buf = buf.to(device=p.device)
                    self.buffers[idx] = buf
                if p.dtype == buf.dtype:
                    tmp = p.detach().clone()
                    p.copy_(buf)
                    buf.copy_(tmp)
                else:
                    master = None if state_lookup is None else state_lookup.get(p, {}).get("master_param")
                    buf_lp = buf.to(dtype=p.dtype)
                    if master is not None and torch.equal(p, master.to(device=p.device, dtype=p.dtype)):
                        self._used_master.add(idx)
                        p.copy_(buf_lp)
                    elif self.updates == 0 and torch.equal(p, buf_lp):
                        self._noop_indices.add(idx)
                    else:
                        self._lowprec_backup[idx] = p.detach().to(device="cpu", copy=True)
                        p.copy_(buf_lp)
                swapped_count = idx + 1
            self._swapped = True
        except BaseException:
            for r_idx in range(swapped_count - 1, -1, -1):
                p = self._params[r_idx]
                buf = self.buffers[r_idx]
                if p.dtype == buf.dtype:
                    tmp = p.detach().clone()
                    p.copy_(buf)
                    buf.copy_(tmp)
                elif r_idx in self._used_master and state_lookup is not None:
                    p.copy_(state_lookup[p]["master_param"].to(device=p.device, dtype=p.dtype))
                elif r_idx in self._lowprec_backup:
                    p.copy_(self._lowprec_backup[r_idx].to(device=p.device, dtype=p.dtype))
            self._lowprec_backup.clear()
            self._used_master.clear()
            self._noop_indices.clear()
            self._swapped = False
            raise

    @torch.no_grad()
    def swap_out(self, state_lookup: dict | None = None):
        if not self._swapped:
            return
        restored_count = 0
        try:
            for idx, p in enumerate(self._params):
                buf = self.buffers[idx]
                if p.dtype == buf.dtype:
                    tmp = p.detach().clone()
                    p.copy_(buf)
                    buf.copy_(tmp)
                else:
                    if idx in self._used_master:
                        assert state_lookup is not None
                        p.copy_(state_lookup[p]["master_param"].to(device=p.device, dtype=p.dtype))
                    elif idx in self._lowprec_backup:
                        p.copy_(self._lowprec_backup[idx].to(device=p.device, dtype=p.dtype))
                restored_count = idx + 1
            self._lowprec_backup.clear()
            self._used_master.clear()
            self._noop_indices.clear()
            self._swapped = False
        except BaseException:
            for r_idx in range(restored_count - 1, -1, -1):
                p = self._params[r_idx]
                buf = self.buffers[r_idx]
                if p.dtype == buf.dtype:
                    tmp = p.detach().clone()
                    p.copy_(buf)
                    buf.copy_(tmp)
                elif r_idx in self._used_master or r_idx in self._lowprec_backup:
                    p.copy_(buf.to(dtype=p.dtype))
            raise

    @contextmanager
    def swapped_into(self, state_lookup: dict | None = None):
        was_swapped = self._swapped
        try:
            if not was_swapped:
                self.swap_in(state_lookup=state_lookup)
            yield
        finally:
            if not was_swapped and self._swapped:
                self.swap_out(state_lookup=state_lookup)

    def state_dict(self, *, pid_by_id: dict[int, Any] | None = None, cpu_offload: bool = False) -> dict:
        if self._swapped:
            raise RuntimeError("Call opt.train() before state_dict() so primal weights are active.")
        bufs = [
            (b.detach().to(device="cpu", copy=True) if cpu_offload else b.detach().clone())
            for b in self.buffers
        ]
        out: dict[str, Any] = {
            "p_ema": self.p_ema,
            "h_max": self.h_max,
            "h_min": self.h_min,
            "geodesic_ema": self.geodesic_ema,
            "updates": self.updates,
            "last_w": self.last_w,
            "buffers": bufs,
        }
        if pid_by_id is not None:
            out["pid_order"] = [pid_by_id.get(id(p)) for p in self._params]
        return out

    def load_state_dict(self, d: dict, *, pid_by_id: dict[int, Any] | None = None):
        if self._swapped:
            raise RuntimeError("Call opt.train() before load_state_dict().")
        saved_bufs = d["buffers"]
        saved_pids = d.get("pid_order")
        self.p_ema = float(d["p_ema"])
        self.h_max = float(d.get("h_max", self.h_max))
        self.h_min = float(d.get("h_min", self.h_min))
        self.alpha_min = 1.0 / max(1.0, self.h_max)
        self.geodesic_ema = bool(d.get("geodesic_ema", self.geodesic_ema))
        self.updates = int(d["updates"])
        self.last_w = float(d.get("last_w", 0.0))

        if saved_pids is not None and pid_by_id is not None and len(saved_pids) == len(saved_bufs):
            buf_by_pid = {spid: sb for spid, sb in zip(saved_pids, saved_bufs, strict=True) if spid is not None}
            for i, p in enumerate(self._params):
                cpid = pid_by_id.get(id(p))
                if cpid is not None and cpid in buf_by_pid:
                    sb = buf_by_pid[cpid]
                    if tuple(sb.shape) != tuple(p.shape):
                        raise ValueError(
                            f"PowerDualEMA shape mismatch for param pid={cpid}: saved {tuple(sb.shape)} vs {tuple(p.shape)}"
                        )
                    self.buffers[i] = sb.to(device=p.device, dtype=_state_dtype(p), copy=True)
                else:
                    self.buffers[i] = p.detach().to(dtype=_state_dtype(p), copy=True)
        else:
            if len(saved_bufs) != len(self.buffers):
                raise ValueError(f"PowerDualEMA buffer count mismatch: {len(saved_bufs)} vs {len(self.buffers)}")
            for i, sb in enumerate(saved_bufs):
                p = self._params[i]
                if tuple(sb.shape) != tuple(p.shape):
                    raise ValueError(
                        f"PowerDualEMA shape mismatch at slot {i}: saved {tuple(sb.shape)} vs {tuple(p.shape)}"
                    )
                self.buffers[i] = sb.to(device=p.device, dtype=_state_dtype(p), copy=True)
        self._cached_plan_key = None


def _unwrap_model_wrappers(model: nn.Module) -> nn.Module:
    cur = model
    seen: set[int] = set()
    while id(cur) not in seen:
        seen.add(id(cur))
        nxt = getattr(cur, "module", None)
        if isinstance(nxt, nn.Module):
            cur = nxt
            continue
        nxt = getattr(cur, "_orig_mod", None)
        if isinstance(nxt, nn.Module):
            cur = nxt
            continue
        break
    return cur


_HEAD_SEGMENTS: frozenset[str] = frozenset(
    {"head", "heads", "lm_head", "classifier", "cls_head", "output_head", "score", "logits"}
)


def _extract_module_param_meta(model: nn.Module) -> dict[int, tuple[str, int, bool, bool, bool, bool]]:
    base_model = _unwrap_model_wrappers(model)
    conv_group_by_id: dict[int, int] = {}
    emb_ids: set[int] = set()
    conv_tr_ids: set[int] = set()
    conv_ids: set[int] = set()
    head_ids: set[int] = set()

    last_nd_mod: nn.Module | None = None
    last_nd_mod_name: str = ""
    last_trainable_nd_mod: nn.Module | None = None
    last_trainable_nd_name: str = ""
    for mod_name, mod in base_model.named_modules():
        if isinstance(mod, (nn.Embedding, nn.EmbeddingBag)):
            if getattr(mod, "sparse", False):
                raise ValueError("AdaPolar does not support sparse Embedding/EmbeddingBag; use sparse=False.")
            for p in mod.parameters(recurse=False):
                emb_ids.add(id(p))
            continue
        mod_params = list(mod.parameters(recurse=False))
        has_nd = any(p.ndim >= 2 and p.numel() > 1 for p in mod_params)
        if has_nd:
            last_nd_mod = mod
            last_nd_mod_name = mod_name
            if any(p.ndim >= 2 and p.numel() > 1 and p.requires_grad for p in mod_params):
                last_trainable_nd_mod = mod
                last_trainable_nd_name = mod_name
        if isinstance(mod, (_ConvNd, _ConvTransposeNd)):
            for p in mod_params:
                conv_ids.add(id(p))
        g = getattr(mod, "groups", 1)
        if isinstance(g, int) and g > 1:
            for p in mod_params:
                conv_group_by_id[id(p)] = g
        if isinstance(mod, _ConvTransposeNd):
            for p in mod_params:
                conv_tr_ids.add(id(p))
        if isinstance(mod, nn.Linear) and int(mod.out_features) >= 8 * max(1, int(mod.in_features)):
            for p in mod_params:
                if p.ndim >= 2:
                    head_ids.add(id(p))

    cand_mod = last_trainable_nd_mod if last_trainable_nd_mod is not None else last_nd_mod
    cand_name = last_trainable_nd_name if last_trainable_nd_mod is not None else last_nd_mod_name
    if cand_mod is not None and isinstance(cand_mod, nn.Linear):
        segs = cand_name.lower().split(".")
        is_named_head = any(seg in _HEAD_SEGMENTS for seg in segs)
        is_top_level_head = ("." not in cand_name) and (
            is_named_head or int(cand_mod.out_features) != int(cand_mod.in_features)
        )
        if is_named_head or is_top_level_head:
            for p in cand_mod.parameters(recurse=False):
                if p.ndim >= 2:
                    head_ids.add(id(p))

    meta: dict[int, tuple[str, int, bool, bool, bool, bool]] = {}
    for name, p in base_model.named_parameters():
        if id(p) not in meta:
            meta[id(p)] = (
                name,
                conv_group_by_id.get(id(p), 1),
                id(p) in emb_ids,
                id(p) in conv_tr_ids,
                id(p) in head_ids,
                id(p) in conv_ids,
            )
    return meta


def _infer_param_topology(
    param: torch.Tensor,
    name: str = "",
    conv_groups: int = 1,
    is_embedding: bool = False,
    is_conv_transpose: bool = False,
    is_head: bool = False,
    is_conv: bool = True,
    has_model_meta: bool = False,
    role: str = "auto",
) -> tuple[str, tuple[int, int, int] | None, bool]:
    lname = name.lower()
    is_pos_table = any(tok in lname for tok in ("pos_embed", "positional_embedding", "position_embedding"))
    no_wd_name = (
        lname.endswith(".bias")
        or ("norm" in lname and param.ndim <= 1)
        or ("relative_position_bias" in lname)
        or is_pos_table
    )
    if param.ndim <= 1 or param.numel() == 0 or role == "vector":
        return "vector", None, False

    if param.ndim == 2:
        m, n = int(param.shape[0]), int(param.shape[1])
        if min(m, n) <= 1:
            return "vector", None, False
        num_g, m_g, n_g = 1, m, n
    elif (
        param.ndim == 3
        and has_model_meta
        and (not is_conv)
        and (not is_conv_transpose)
        and int(conv_groups) <= 1
        and int(param.shape[0]) > 1
        and min(int(param.shape[1]), int(param.shape[2])) > 8
    ):
        # 3D batched linear / MoE expert tensor `(num_experts, d_out, d_in)`
        num_g, m_g, n_g = int(param.shape[0]), int(param.shape[1]), int(param.shape[2])
    else:
        spatial = 1
        for d in param.shape[2:]:
            spatial *= int(d)
        g = max(1, int(conv_groups))
        if is_conv_transpose:
            c_in, c_out_pg = int(param.shape[0]), int(param.shape[1])
            num_g, m_g, n_g = (g, c_in // g, c_out_pg * spatial) if (g > 1 and c_in % g == 0) else (1, c_in, c_out_pg * spatial)
        else:
            c_out, c_in_pg = int(param.shape[0]), int(param.shape[1])
            num_g, m_g, n_g = (g, c_out // g, c_in_pg * spatial) if (g > 1 and c_out % g == 0) else (1, c_out, c_in_pg * spatial)
        if min(m_g, n_g) <= 1:
            return "vector", None, False

    has_wd = not no_wd_name
    if role != "auto":
        if role not in ("embed", "head", "hidden", "lookup"):
            raise ValueError(f"Invalid explicit role: {role!r}")
        return role, (num_g, m_g, n_g), has_wd

    if is_embedding:
        return "embed", (num_g, m_g, n_g), has_wd
    if is_pos_table:
        return "lookup", (num_g, m_g, n_g), False
    if is_head or min(m_g, n_g) <= 8:
        return "head", (num_g, m_g, n_g), has_wd
    return "hidden", (num_g, m_g, n_g), has_wd


def _compute_induced_aspect_scale(
    param: torch.Tensor,
    kind: str,
    conv_groups: int,
    is_conv_transpose: bool,
    aspect_mode: str,
) -> float:
    if kind != "hidden" or aspect_mode == "frob":
        return 1.0
    g = max(1, int(conv_groups))
    if param.ndim == 2:
        d_out_ch, d_in_ch = int(param.shape[0]), int(param.shape[1])
    elif is_conv_transpose:
        d_in_ch = int(param.shape[0]) // g if (g > 1 and int(param.shape[0]) % g == 0) else int(param.shape[0])
        d_out_ch = int(param.shape[1])
    else:
        d_out_ch = int(param.shape[0]) // g if (g > 1 and int(param.shape[0]) % g == 0) else int(param.shape[0])
        d_in_ch = int(param.shape[1])
    ratio = float(max(1, d_out_ch)) / float(max(1, d_in_ch))
    if aspect_mode == "sym_spectral":
        return min(1.0, math.sqrt(ratio))
    if aspect_mode == "rms_induced":
        return min(1.0, ratio)
    raise ValueError(f"Unknown aspect_mode: {aspect_mode!r}")


class _MatrixBucketBank:
    """Contiguous `(B, m_long, k)` state bank with built-in Schur `carry` coverage buffers."""

    def __init__(self, group_idx: int, items: list[tuple[torch.Tensor, dict, dict, bool]], *, use_bf16_rot: bool, b1: float, b2: float):
        self.group_idx = int(group_idx)
        self.b_cnt = len(items)
        p0, st0, topo0, allow_wd0 = items[0]
        self.dev = p0.device
        self.p_dtype = p0.dtype
        self.sdtype = st0["exp_avg"].dtype
        self.kind = str(topo0["kind"])
        self.m_long = int(topo0["m_long"])
        self.k = int(topo0["k"])
        self.blocks: list[int] = list(topo0["blocks"])
        self.nb = len(self.blocks)
        self.bsz = int(self.blocks[0])
        self.aspect_sc = float(topo0.get("aspect_scale", 1.0))
        self.allow_wd = bool(allow_wd0)
        self.has_master = st0.get("master_param") is not None
        self.has_anchor = "anchor" in st0

        self.is_lookup_or_lowrank = self.kind in ("lookup", "embed", "head")
        # All direct elementwise-ratio IO tables (`embed`, `lookup`, `head`) rotate in exact IEEE FP32
        self.is_ieee_fp32_rot = self.is_lookup_or_lowrank
        self.params: list[torch.Tensor] = [it[0] for it in items]
        self.p_datas: list[torch.Tensor] = [it[0].data for it in items]
        self.states: list[dict] = [it[1] for it in items]
        self.topos: list[dict] = [it[2] for it in items]
        self.transposed_flags: list[bool] = [bool(it[2]["transposed"]) for it in items]
        self.mat_shapes: list[tuple[int, int]] = [tuple(it[2]["mat_shape"]) for it in items]
        self.slots: list[int] = [int(it[2]["slot"]) for it in items]
        self.w_refs: list[torch.Tensor] = [it[1]["master_param"] if self.has_master else it[0].data for it in items]
        self.anchors: list[torch.Tensor] | None = [it[1]["anchor"] for it in items] if self.has_anchor else None

        self.is_sparse_cov = (self.kind in ("embed", "lookup")) and (not any(self.transposed_flags))
        self.w_init_vec = torch.tensor(
            [
                max(1e-8, float(it[1].get("init_w_norm", 0.025 * math.sqrt(float(max(1, self.m_long * self.k))))))
                for it in items
            ],
            device=self.dev,
            dtype=torch.float32,
        )

        self.exp_avg = torch.empty((self.b_cnt, self.m_long, self.k), device=self.dev, dtype=self.sdtype)
        self.v_rot = torch.empty((self.b_cnt, self.m_long, self.k), device=self.dev, dtype=self.sdtype)
        self.gram = torch.empty((self.b_cnt * self.nb, self.bsz, self.bsz), device=self.dev, dtype=self.sdtype)
        self.axis = torch.empty((self.b_cnt * self.nb, self.bsz, self.bsz), device=self.dev, dtype=self.sdtype)

        for i, (_, st_i, topo_i, _) in enumerate(items):
            m_i, n_i = topo_i["mat_shape"]
            tr_i = bool(topo_i["transposed"])
            ea_old = st_i["exp_avg"].reshape(m_i, n_i)
            self.exp_avg[i].copy_(ea_old.T if tr_i else ea_old)
            st_i["exp_avg"] = self.exp_avg[i].T if tr_i else self.exp_avg[i]

            vr_old = st_i["v_rot"].reshape(self.m_long, self.k)
            self.v_rot[i].copy_(vr_old)
            st_i["v_rot"] = self.v_rot[i]

            g_sl = self.gram[i * self.nb : (i + 1) * self.nb]
            a_sl = self.axis[i * self.nb : (i + 1) * self.nb]
            g_sl.copy_(st_i["gram"])
            a_sl.copy_(st_i["axis"])
            st_i["gram"] = g_sl
            st_i["axis"] = a_sl

        # Sparse lookup tables execute rotations in exact IEEE FP32 so orthogonal cancellation never breaches `eps`
        self.rdt = self.sdtype if self.is_ieee_fp32_rot else _rotation_compute_dtype(self.dev, self.sdtype, use_bf16_rot)
        self.axis_rot: torch.Tensor = self.axis.to(self.rdt) if self.rdt != self.sdtype else self.axis

        if self.is_sparse_cov:
            rc_dt = torch.float64 if self.sdtype == torch.float64 else torch.float32
            rc_cap = 1e300 if rc_dt == torch.float64 else 1e38
            self._row_cov: torch.Tensor | None = torch.zeros(
                (self.b_cnt * self.nb, self.m_long, 1), device=self.dev, dtype=rc_dt
            )
            for i, st_i in enumerate(self.states):
                sl = self._row_cov[i * self.nb : (i + 1) * self.nb]
                prev_rc = st_i.get("_row_cov")
                if torch.is_tensor(prev_rc) and prev_rc.shape == sl.shape:
                    sl.copy_(prev_rc.to(device=self.dev, dtype=rc_dt).clamp(min=0.0, max=rc_cap))
                elif int(st_i["step"]) > 0:
                    c_init = min(float(_closed_form_dense_cov(int(st_i["step"]), b1, b2)), rc_cap)
                    vr_i = self.v_rot[i]
                    if self.nb == 1:
                        act_b = vr_i.abs().amax(dim=-1, keepdim=True) > 0
                    else:
                        act_b = (
                            vr_i.reshape(self.m_long, self.nb, self.bsz)
                            .permute(1, 0, 2)
                            .abs()
                            .amax(dim=-1, keepdim=True)
                            > 0
                        )
                    sl.copy_(torch.where(act_b, c_init, 0.0))
                st_i["_row_cov"] = sl
            self._dense_cov = 0.0
        else:
            self._row_cov = None
            self._dense_cov = min(1e300, float(st0.get("_dense_cov", _closed_form_dense_cov(int(st0["step"]), b1, b2))))
            for st_i in self.states:
                st_i["_dense_cov"] = self._dense_cov

        elems_per_mat = max(1, self.m_long * self.k)
        self.chunk_sz = max(1, MAX_FAST_SUBBATCH_ELEMS // elems_per_mat)
        self.sub_ranges: list[tuple[int, int, list[int]]] = []
        for s in range(0, self.b_cnt, self.chunk_sz):
            e = min(self.b_cnt, s + self.chunk_sz)
            self.sub_ranges.append((s, e, self.slots[s:e]))


class _VectorBucketBank:
    """Pre-grouped multi-tensor `_foreach` bucket for 1D gain and bias vectors."""

    def __init__(
        self,
        group_idx: int,
        dev: torch.device,
        allow_wd: bool,
        is_bias: bool,
        has_master: bool,
        has_anchor: bool,
        items: list[tuple[torch.Tensor, dict]],
    ):
        self.group_idx = int(group_idx)
        self.dev = dev
        self.allow_wd = bool(allow_wd)
        self.is_bias = bool(is_bias)
        self.has_master = bool(has_master)
        self.has_anchor = bool(has_anchor)
        self.params = [it[0] for it in items]
        self.p_datas = [it[0].data for it in items]
        self.states = [it[1] for it in items]
        self.sdtype = self.states[0]["exp_avg"].dtype
        self.exp_avgs = [st["exp_avg"] for st in self.states]
        self.exp_avg_sqs = [st["exp_avg_sq"] for st in self.states]
        self.w_refs = [st["master_param"] if has_master else p.data for p, st in items]
        self.anchors = [st["anchor"] for _, st in items] if has_anchor else None


def _validate_group_hyperparams(cfg: dict[str, Any]):
    mode = str(cfg["mode"])
    if mode not in _VALID_MODES:
        raise ValueError(f"mode must be in {_VALID_MODES}, got {mode!r}")
    lr_v = float(cfg["lr"])
    if not math.isfinite(lr_v) or lr_v < 0.0:
        raise ValueError(f"Invalid learning rate: {lr_v}")
    b1, b2 = float(cfg["betas"][0]), float(cfg["betas"][1])
    if not (0.0 <= b1 < 1.0 and 0.0 < b2 < 1.0):
        raise ValueError(f"betas must satisfy 0 <= b1 < 1 and 0 < b2 < 1, got {(b1, b2)}")
    eps_v = float(cfg["eps"])
    if not math.isfinite(eps_v) or eps_v <= 0.0:
        raise ValueError(f"eps must be > 0, got {eps_v}")
    wd_v = float(cfg["weight_decay"])
    if not math.isfinite(wd_v) or wd_v < 0.0:
        raise ValueError(f"weight_decay must be >= 0, got {wd_v}")
    if int(cfg["basis_refresh"]) < 1:
        raise ValueError(f"basis_refresh must be >= 1, got {cfg['basis_refresh']}")
    if int(cfg["max_basis_block"]) < 2 or int(cfg["max_polar_block"]) < 2:
        raise ValueError("max_basis_block and max_polar_block must be >= 2.")
    io_blk = cfg.get("io_max_basis_block")
    if io_blk is not None and int(io_blk) < 2:
        raise ValueError(f"io_max_basis_block must be None or >= 2, got {io_blk}")
    if str(cfg["polar_kernel"]) not in _VALID_POLAR_KERNELS:
        raise ValueError(f"polar_kernel must be in {_VALID_POLAR_KERNELS}, got {cfg['polar_kernel']!r}")
    if str(cfg["spectral_mode"]) not in _VALID_SPECTRAL_MODES:
        raise ValueError(f"spectral_mode must be in {_VALID_SPECTRAL_MODES}, got {cfg['spectral_mode']!r}")
    if str(cfg["riemann_grad_mode"]) not in _VALID_RIEMANN_MODES:
        raise ValueError(f"riemann_grad_mode must be in {_VALID_RIEMANN_MODES}, got {cfg['riemann_grad_mode']!r}")
    if str(cfg["aspect_mode"]) not in _VALID_ASPECT_MODES:
        raise ValueError(f"aspect_mode must be in {_VALID_ASPECT_MODES}, got {cfg['aspect_mode']!r}")
    if str(cfg.get("role", "auto")) not in _VALID_ROLES:
        raise ValueError(f"role must be in {_VALID_ROLES}, got {cfg.get('role')!r}")


class AdaPolar(Optimizer):
    """
    Standalone Pure-Spatial AdaPolar Optimizer (`v7_fast + Schur carry`).

    Works seamlessly with standard `torch.optim.lr_scheduler` (`scheduler.step()` updating `group["lr"]`)
    as well as explicit `optimizer.step(lr_ratio=...)`.

    Engineering options (set at construction on all ranks):
    - gradients_prechecked: skip the finite check ONLY after upstream full gradient validation.
      Sharding requires identical reduced gradients, ordering and active sets on all ranks.
    - report_delta: read local delta diagnostics synchronously. False omits those keys.
    - ieee_qr_check: validate FP32 orthogonality without TF32 input rounding.
    - broadcast_bucket_bytes: optional soft pack target. Contiguous singleton tensors
      broadcast directly. A single tensor may exceed the target and is not split.
    When last_step_skipped is true the optimizer rejected nonfinite gradients.
    External schedulers must follow successful updates.
    """

    def __init__(
        self,
        model_or_params: nn.Module | Iterable,
        lr: float = 3.0e-3,
        betas: tuple[float, float] = (0.95, 0.95),
        eps: float = 1e-8,
        weight_decay: float | None = None,
        mode: str = "pretrain",
        alpha_floor: float = 0.25,
        delta_polar: float = 0.12,
        nesterov_2d: bool = True,
        aspect_mode: str = "frob",
        spectral_mode: str = "ang_homotopy",
        polar_kernel: str = "monotone_s8",
        riemann_grad_mode: str = "hidden",
        bias_lr_mult: float = 1.0,
        max_basis_block: int = MAX_BASIS_BLOCK,
        io_max_basis_block: int | None = MAX_BASIS_BLOCK,
        max_polar_block: int = MAX_POLAR_BLOCK,
        basis_refresh: int = BASIS_REFRESH,
        bf16_rotations: bool = True,
        ddp_shard: bool = True,
        process_group: Any = None,
        track_dual: bool = True,
        p_ema: float = 16.0,
        h_max: float = 96.0,
        h_min: float = 8.0,
        geodesic_dual_ema: bool = True,
        model: nn.Module | None = None,
        *,
        fast_qr: bool = True,
        gram_fused_polar: bool = True,
        gradients_prechecked: bool = False,
        report_delta: bool = True,
        ieee_qr_check: bool = True,
        broadcast_bucket_bytes: int | None = None,
    ):
        if isinstance(model_or_params, torch.Tensor):
            raise TypeError("model_or_params cannot be a single Tensor; pass an nn.Module or iterable of Tensors/dicts.")
        if mode not in _VALID_MODES:
            raise ValueError(f"mode must be 'pretrain' or 'finetune', got {mode!r}")
        if weight_decay is None:
            weight_decay = 0.10 if mode == "pretrain" else 0.01

        target_model: nn.Module | None = model
        if isinstance(model_or_params, nn.Module):
            target_model = model_or_params
            params_iter: Any = list(model_or_params.parameters())
        else:
            params_iter = model_or_params

        self._has_model_meta = target_model is not None
        self._warned_missing_meta = False
        self._param_meta: dict[int, tuple[str, int, bool, bool, bool, bool]] = (
            _extract_module_param_meta(target_model) if target_model is not None else {}
        )
        self._topology: dict[int, dict[str, Any]] = {}
        self._topo_grp_sig: tuple | None = None
        self._compiled_plan_key: tuple | None = None
        self._mat_banks: list[_MatrixBucketBank] = []
        self._vec_banks: list[_VectorBucketBank] = []
        self._fallback_items: list[tuple[int, torch.Tensor, dict, dict, bool]] = []
        self._shard_owner: dict[int, int] = {}
        self._shard_plan_sig: tuple[int, tuple[int, ...]] | None = None
        self._rank_bcast_lists: dict[int, list[tuple[torch.dtype, torch.device, int, list[torch.Tensor]]]] = {}
        self._all_params: list[torch.Tensor] = []
        self._tracked_param_ids: set[int] = set()
        self.dual_tracker: PowerDualEMA | None = None
        self.bf16_rotations = bool(bf16_rotations)
        self.ddp_shard = bool(ddp_shard)
        self.process_group = process_group
        self.fast_qr = bool(fast_qr)
        self.gram_fused_polar = bool(gram_fused_polar)
        self.gradients_prechecked = bool(gradients_prechecked)
        self.report_delta = bool(report_delta)
        self.ieee_qr_check = bool(ieee_qr_check)
        if broadcast_bucket_bytes is not None and (
            not isinstance(broadcast_bucket_bytes, int) or broadcast_bucket_bytes < 1
        ):
            raise ValueError("broadcast_bucket_bytes must be a positive integer or None")
        self.broadcast_bucket_bytes = broadcast_bucket_bytes
        self.last_step_skipped = False
        self.global_step = 0
        self._in_eval_mode = False
        self.last_step_info: dict[str, Any] = {}

        defaults = dict(
            lr=float(lr),
            betas=(float(betas[0]), float(betas[1])),
            eps=float(eps),
            weight_decay=float(weight_decay),
            mode=str(mode),
            alpha_floor=float(alpha_floor),
            delta_polar=float(delta_polar),
            nesterov_2d=bool(nesterov_2d),
            aspect_mode=str(aspect_mode),
            spectral_mode=str(spectral_mode),
            polar_kernel=str(polar_kernel),
            riemann_grad_mode=str(riemann_grad_mode),
            bias_lr_mult=float(bias_lr_mult),
            max_basis_block=int(max_basis_block),
            io_max_basis_block=(None if io_max_basis_block is None else int(io_max_basis_block)),
            max_polar_block=int(max_polar_block),
            basis_refresh=int(basis_refresh),
            role="auto",
            decay_vectors=False,
            is_embedding=False,
            is_head=False,
            conv_groups=1,
            is_conv_transpose=False,
        )
        _validate_group_hyperparams(defaults)
        super().__init__(params_iter, defaults)

        self._rebuild_topology()
        self._resync_tracked_params()

        self.dual_tracker = (
            PowerDualEMA(self._all_params, p_ema=p_ema, h_max=h_max, h_min=h_min, geodesic_ema=geodesic_dual_ema)
            if track_dual
            else None
        )

    def _resync_tracked_params(self) -> list[torch.Tensor]:
        added: list[torch.Tensor] = []
        for grp in self.param_groups:
            for p in grp["params"]:
                if (p.requires_grad or p.grad is not None) and id(p) not in self._tracked_param_ids:
                    self._tracked_param_ids.add(id(p))
                    self._all_params.append(p)
                    added.append(p)
        if added and self.dual_tracker is not None:
            self.dual_tracker.register_params(added)
        return added

    def add_param_group(self, param_group: dict) -> None:
        pg = dict(param_group)
        raw_params = pg.get("params")
        if isinstance(raw_params, torch.Tensor):
            pg["params"] = [raw_params]
        elif raw_params is not None:
            dedup_p: list[torch.Tensor] = []
            seen_g: set[int] = set()
            for p in raw_params:
                if id(p) not in seen_g:
                    seen_g.add(id(p))
                    dedup_p.append(p)
            pg["params"] = dedup_p
        init_base = float(pg.get("base_lr", pg.get("max_lr", pg.get("initial_lr", pg.get("lr", self.defaults["lr"])))))
        pg["base_lr"] = init_base
        merged_check = dict(self.defaults)
        merged_check.update({k: v for k, v in pg.items() if k != "params"})
        _validate_group_hyperparams(merged_check)
        super().add_param_group(pg)
        # The growing parameter-id signature triggers assignment of new owners.
        # Keep existing owners, whose historical state has not migrated.
        self._compiled_plan_key = None
        if hasattr(self, "_topology"):
            self._rebuild_topology()
            self._resync_tracked_params()

    def _rebuild_topology(self):
        self._topology.clear()
        slot_idx = 0
        for grp in self.param_groups:
            role_g = str(grp.get("role", "auto"))
            aspect_mode_g = str(grp.get("aspect_mode", "frob"))
            max_b_blk = int(grp["max_basis_block"])
            io_b_blk = grp.get("io_max_basis_block", max_b_blk)
            grp_is_emb = bool(grp.get("is_embedding", False))
            grp_is_hd = bool(grp.get("is_head", False))
            grp_c_groups = int(grp.get("conv_groups", 1))
            grp_is_ctr = bool(grp.get("is_conv_transpose", False))
            for p in grp["params"]:
                pid = id(p)
                if pid in self._topology:
                    continue
                if pid in self._param_meta:
                    name, c_groups, is_emb, is_ctr, is_hd, is_conv = self._param_meta[pid]
                else:
                    name = ""
                    c_groups = grp_c_groups
                    is_emb = grp_is_emb
                    is_ctr = grp_is_ctr
                    is_hd = grp_is_hd
                    is_conv = True
                    if (
                        not self._has_model_meta
                        and not self._warned_missing_meta
                        and role_g == "auto"
                        and not (grp_is_emb or grp_is_hd or grp_c_groups > 1 or grp_is_ctr)
                        and p.ndim >= 2
                        and (
                            (p.ndim >= 3 and int(p.shape[1]) == 1)
                            or (p.ndim == 2 and max(p.shape) >= 8 * max(1, min(p.shape)))
                        )
                    ):
                        self._warned_missing_meta = True
                        warnings.warn(
                            "AdaPolar received bare parameter tensors without `model=` or explicit `role=`/"
                            "`is_embedding=`/`conv_groups=`. Pass `AdaPolar(model, ...)` or `AdaPolar(param_groups, model=model)` "
                            "so `nn.Embedding`, `lm_head`, and grouped/depthwise convolutions are routed automatically.",
                            UserWarning,
                            stacklevel=3,
                        )
                kind, shape3, has_wd = _infer_param_topology(
                    p,
                    name=name,
                    conv_groups=c_groups,
                    is_embedding=is_emb,
                    is_conv_transpose=is_ctr,
                    is_head=is_hd,
                    is_conv=is_conv,
                    has_model_meta=self._has_model_meta,
                    role=role_g,
                )
                is_bias = name.lower().endswith(".bias")
                if kind == "vector" or shape3 is None:
                    is_bias = is_bias or (".bias" in name.lower()) or (name.lower() == "bias")
                    self._topology[pid] = dict(kind="vector", has_wd=has_wd, is_bias=is_bias)
                else:
                    num_g, m_g, n_g = shape3
                    # Keep vocabulary rows unmixed on dim 0 (`tr = False`) even for small-vocab (`vocab < d_model`) tables
                    tr = False if kind in ("embed", "lookup") else (m_g < n_g)
                    m_long, k = (n_g, m_g) if tr else (m_g, n_g)
                    eff_blk = max_b_blk if (kind == "hidden" or io_b_blk is None) else int(io_b_blk)
                    blocks = _partition_short_dim(k, max_block=eff_blk)
                    uniform_blocks = len(set(blocks)) == 1
                    aspect_sc = _compute_induced_aspect_scale(p, kind, c_groups, is_ctr, aspect_mode_g)
                    self._topology[pid] = dict(
                        kind=kind,
                        has_wd=has_wd,
                        is_bias=False,
                        num_groups=num_g,
                        mat_shape=(m_g, n_g),
                        transposed=tr,
                        m_long=m_long,
                        k=k,
                        blocks=blocks,
                        uniform_blocks=uniform_blocks,
                        aspect_scale=aspect_sc,
                        slot=slot_idx,
                    )
                    slot_idx += 1

    def _init_param_state(self, p: torch.Tensor, group: dict):
        st = self.state[p]
        topo = self._topology[id(p)]
        sdtype = _state_dtype(p)
        need_anchor = (
            str(group["mode"]) == "finetune"
            and float(group["weight_decay"]) > 0.0
            and (bool(topo["has_wd"]) or bool(group.get("decay_vectors", False)))
        )
        if "step" in st:
            if p.dtype not in (torch.float16, torch.bfloat16):
                st.pop("master_param", None)
            if torch.is_tensor(st.get("exp_avg")) and (
                st["exp_avg"].device != p.device or st["exp_avg"].dtype != sdtype
            ):
                rc_dt = torch.float64 if sdtype == torch.float64 else torch.float32
                for sk, sv in list(st.items()):
                    if torch.is_tensor(sv):
                        dt_t = rc_dt if sk.startswith("_row_cov") else sdtype
                        st[sk] = sv.to(device=p.device, dtype=dt_t, copy=True).contiguous()
            if p.dtype in (torch.float16, torch.bfloat16) and st.get("master_param") is None:
                st["master_param"] = p.detach().to(dtype=sdtype, copy=True)
            if need_anchor and "anchor" not in st:
                src_anc = st["master_param"] if st.get("master_param") is not None else p
                st["anchor"] = src_anc.detach().to(dtype=sdtype, copy=True)
            if topo["kind"] != "vector":
                num_g = int(topo["num_groups"])
                blocks = topo["blocks"]
                if bool(topo["uniform_blocks"]):
                    bsz = int(blocks[0])
                    tot_b = num_g * len(blocks)
                    if (not torch.is_tensor(st.get("gram"))) or st["gram"].shape != (tot_b, bsz, bsz):
                        for k_old in [k_s for k_s in st if k_s.startswith(("gram_", "axis_"))]:
                            del st[k_old]
                        st.pop("_row_cov", None)
                        st["gram"] = torch.zeros((tot_b, bsz, bsz), device=p.device, dtype=sdtype)
                        st["axis"] = torch.eye(bsz, device=p.device, dtype=sdtype).unsqueeze(0).expand(tot_b, bsz, bsz).clone()
                else:
                    need_re = ("gram" in st) or any(
                        (not torch.is_tensor(st.get(f"gram_{bi}"))) or st[f"gram_{bi}"].shape != (num_g, bsz_i, bsz_i)
                        for bi, bsz_i in enumerate(blocks)
                    )
                    if need_re:
                        st.pop("gram", None)
                        st.pop("axis", None)
                        st.pop("_row_cov", None)
                        for k_old in [k_s for k_s in st if k_s.startswith(("gram_", "axis_"))]:
                            del st[k_old]
                        for b_idx, bsz_i in enumerate(blocks):
                            st[f"gram_{b_idx}"] = torch.zeros((num_g, bsz_i, bsz_i), device=p.device, dtype=sdtype)
                            st[f"axis_{b_idx}"] = (
                                torch.eye(bsz_i, device=p.device, dtype=sdtype).unsqueeze(0).expand(num_g, bsz_i, bsz_i).clone()
                            )
            return

        st["step"] = 0
        if p.dtype in (torch.float16, torch.bfloat16):
            st["master_param"] = p.detach().to(dtype=sdtype, copy=True)
        if need_anchor:
            st["anchor"] = p.detach().to(dtype=sdtype, copy=True)

        if topo["kind"] == "vector":
            st["exp_avg"] = torch.zeros(p.shape, device=p.device, dtype=sdtype)
            st["exp_avg_sq"] = torch.zeros(p.shape, device=p.device, dtype=sdtype)
        else:
            num_g = int(topo["num_groups"])
            m_long, k = int(topo["m_long"]), int(topo["k"])
            blocks = topo["blocks"]
            st["init_w_norm"] = max(1e-8, float(_tensor_list_l2_norms_f32([p.detach()])[0].item()))
            st["exp_avg"] = torch.zeros(p.shape, device=p.device, dtype=sdtype)
            st["v_rot"] = (
                torch.zeros((num_g, m_long, k), device=p.device, dtype=sdtype)
                if num_g > 1
                else torch.zeros((m_long, k), device=p.device, dtype=sdtype)
            )
            if bool(topo["uniform_blocks"]):
                bsz = int(blocks[0])
                tot_b = num_g * len(blocks)
                st["gram"] = torch.zeros((tot_b, bsz, bsz), device=p.device, dtype=sdtype)
                st["axis"] = torch.eye(bsz, device=p.device, dtype=sdtype).unsqueeze(0).expand(tot_b, bsz, bsz).clone()
            else:
                for b_idx, bsz in enumerate(blocks):
                    st[f"gram_{b_idx}"] = torch.zeros((num_g, bsz, bsz), device=p.device, dtype=sdtype)
                    st[f"axis_{b_idx}"] = torch.eye(bsz, device=p.device, dtype=sdtype).unsqueeze(0).expand(num_g, bsz, bsz).clone()

    def _estimate_shard_cost(self, p: torch.Tensor) -> int:
        n_el = max(1, int(p.numel()))
        topo = self._topology.get(id(p))
        if topo is None or topo["kind"] == "vector":
            return n_el
        kind = str(topo["kind"])
        if kind in ("embed", "lookup"):
            return 12 * n_el
        if kind == "head":
            return 8 * n_el
        bsz = int(topo["blocks"][0]) if topo.get("blocks") else min(p.shape)
        nb = len(topo.get("blocks", (1,)))
        num_g = int(topo.get("num_groups", 1))
        return 6 * n_el + 2 * num_g * nb * (bsz ** 3)

    def _ensure_shard_plan(self, wsz: int):
        all_p = [p for g in self.param_groups for p in g["params"]]
        seen: set[int] = set()
        uniq_p: list[torch.Tensor] = []
        for p in all_p:
            pid = id(p)
            if pid not in seen and (p.requires_grad or p.grad is not None or pid in self._shard_owner):
                seen.add(pid)
                uniq_p.append(p)
        sig = (wsz, tuple(id(p) for p in uniq_p))
        if self._shard_plan_sig == sig:
            return

        preserve_existing = self._shard_plan_sig is not None and self._shard_plan_sig[0] == wsz and bool(self._shard_owner)
        loads = [0] * wsz
        if preserve_existing:
            active_ids = {id(p) for p in uniq_p}
            for stale_pid in [k_id for k_id in self._shard_owner if k_id not in active_ids]:
                del self._shard_owner[stale_pid]
            unassigned: list[torch.Tensor] = []
            for p in uniq_p:
                pid = id(p)
                if pid in self._shard_owner:
                    loads[self._shard_owner[pid]] += self._estimate_shard_cost(p)
                else:
                    unassigned.append(p)
            ranked = sorted(enumerate(unassigned), key=lambda ip: (self._estimate_shard_cost(ip[1]), ip[1].numel()), reverse=True)
        else:
            self._shard_owner.clear()
            ranked = sorted(enumerate(uniq_p), key=lambda ip: (self._estimate_shard_cost(ip[1]), ip[1].numel()), reverse=True)

        for _orig_idx, p in ranked:
            r_min = min(range(wsz), key=lambda r: loads[r])
            self._shard_owner[id(p)] = r_min
            loads[r_min] += self._estimate_shard_cost(p)
        self._shard_plan_sig = sig
        self._compiled_plan_key = None

    def _unbind_active_banks(self):
        """Detach per-parameter state views from contiguous bank storages before rebuilding banks."""
        for bank in self._mat_banks:
            for i, p in enumerate(bank.params):
                st_i = bank.states[i]
                if "exp_avg" in st_i and torch.is_tensor(st_i["exp_avg"]):
                    st_i["exp_avg"] = st_i["exp_avg"].reshape_as(p).clone(memory_format=torch.contiguous_format)
                for k_name in ("v_rot", "gram", "axis", "_row_cov"):
                    if k_name in st_i and torch.is_tensor(st_i[k_name]):
                        st_i[k_name] = st_i[k_name].clone(memory_format=torch.contiguous_format)
        self._mat_banks.clear()

    @staticmethod
    def _stack_oriented_grads(
        params: list[torch.Tensor],
        mat_shapes: list[tuple[int, int]],
        tr_flags: list[bool],
        indices: Iterable[int],
        m_long: int,
        k: int,
        dev: torch.device,
        sdtype: torch.dtype,
    ) -> torch.Tensor:
        raw_oriented: list[torch.Tensor] = []
        for idx in indices:
            g_i = params[idx].grad.detach().reshape(mat_shapes[idx])
            raw_oriented.append(g_i.T if tr_flags[idx] else g_i)
        cnt = len(raw_oriented)
        if cnt == 1:
            g0 = raw_oriented[0]
            if g0.dtype == sdtype and g0.is_contiguous():
                return g0.clone().unsqueeze_(0)
            out = torch.empty((1, m_long, k), device=dev, dtype=sdtype)
            out[0].copy_(g0)
            return out
        out = torch.empty((cnt, m_long, k), device=dev, dtype=sdtype)
        torch._foreach_copy_([out[i] for i in range(cnt)], raw_oriented)
        return out

    def _layout_signature(self):
        return tuple(
            (
                int(g["max_basis_block"]),
                g.get("io_max_basis_block"),
                str(g.get("aspect_mode", "frob")),
                str(g.get("role", "auto")),
                bool(g.get("is_embedding", False)),
                bool(g.get("is_head", False)),
                int(g.get("conv_groups", 1)),
                bool(g.get("is_conv_transpose", False)),
            )
            for g in self.param_groups
        )

    def _ensure_execution_plan(self, active_grad_params: list[torch.Tensor], sharding_now: bool, wsz: int, my_rank: int):
        topo_grp_sig = self._layout_signature()
        if self._topo_grp_sig != topo_grp_sig:
            if self._topo_grp_sig is not None:
                for idx, old_sig in enumerate(self._topo_grp_sig):
                    if old_sig != topo_grp_sig[idx] and self.global_step > 0:
                        raise ValueError("Live layout changes require an explicit state conversion or a fresh optimizer")
            for g in self.param_groups:
                _validate_group_hyperparams(g)
            self._rebuild_topology()
            self._topo_grp_sig = topo_grp_sig
            if sharding_now and not self._shard_owner:
                self._shard_plan_sig = None
                self._ensure_shard_plan(wsz)

        active_sig = tuple((id(p), p.data.data_ptr(), p.device, p.dtype) for p in active_grad_params)
        grp_sig = tuple(
            (
                str(g["mode"]),
                float(g["weight_decay"]) > 0.0,
                bool(g.get("decay_vectors", False)),
                int(g["max_polar_block"]),
                topo_grp_sig[i_g],
            )
            for i_g, g in enumerate(self.param_groups)
        )
        plan_key = (sharding_now, wsz, my_rank, self.bf16_rotations, grp_sig, active_sig)
        if self._compiled_plan_key == plan_key:
            return

        if self._mat_banks:
            self._unbind_active_banks()
        self._vec_banks.clear()
        self._fallback_items.clear()
        self._rank_bcast_lists.clear()
        active_set = {id(p) for p in active_grad_params}
        seen_plan: set[int] = set()

        for g_idx, group in enumerate(self.param_groups):
            decay_vecs = bool(group.get("decay_vectors", False))
            max_pol_blk = int(group["max_polar_block"])
            mode = str(group["mode"])
            b1, b2 = float(group["betas"][0]), float(group["betas"][1])

            mat_groups: dict[tuple, list[tuple[torch.Tensor, dict, dict, bool]]] = defaultdict(list)
            vec_groups: dict[tuple, list[tuple[torch.Tensor, dict]]] = defaultdict(list)

            for p in group["params"]:
                pid = id(p)
                if pid not in active_set or pid in seen_plan:
                    continue
                seen_plan.add(pid)
                if sharding_now and self._shard_owner[pid] != my_rank:
                    continue
                self._init_param_state(p, group)
                st = self.state[p]
                topo = self._topology[pid]
                sdtype = st["exp_avg"].dtype
                allow_wd = bool(topo["has_wd"]) or decay_vecs

                if topo["kind"] == "vector":
                    is_bias = bool(topo.get("is_bias", False))
                    vkey = (
                        p.device,
                        p.dtype,
                        sdtype,
                        int(st["step"]),
                        allow_wd,
                        is_bias,
                        (st.get("master_param") is not None),
                        ("anchor" in st and mode == "finetune"),
                    )
                    vec_groups[vkey].append((p, st))
                elif (
                    int(topo["num_groups"]) == 1
                    and bool(topo["uniform_blocks"])
                    and str(topo["kind"]) in ("hidden", "embed", "head", "lookup")
                    and (str(topo["kind"]) != "hidden" or int(topo["k"]) <= max_pol_blk)
                ):
                    mkey = (
                        p.device,
                        p.dtype,
                        sdtype,
                        str(topo["kind"]),
                        bool(topo["transposed"]) if str(topo["kind"]) in ("embed", "lookup") else False,
                        int(topo["m_long"]),
                        int(topo["k"]),
                        tuple(topo["blocks"]),
                        round(float(topo.get("aspect_scale", 1.0)), 8),
                        int(st["step"]),
                        allow_wd,
                        (st.get("master_param") is not None),
                        ("anchor" in st and mode == "finetune"),
                    )
                    mat_groups[mkey].append((p, st, topo, allow_wd))
                else:
                    if "_dense_cov" not in st:
                        st["_dense_cov"] = _closed_form_dense_cov(int(st["step"]), b1, b2)
                    self._fallback_items.append((g_idx, p, st, topo, allow_wd))

            for _, m_items in mat_groups.items():
                self._mat_banks.append(_MatrixBucketBank(g_idx, m_items, use_bf16_rot=self.bf16_rotations, b1=b1, b2=b2))

            for (dev, _pdt, _sdt, _ps, allow_wd_v, is_bias_v, has_m, has_anc), v_items in vec_groups.items():
                self._vec_banks.append(_VectorBucketBank(g_idx, dev, allow_wd_v, is_bias_v, has_m, has_anc, v_items))

        if sharding_now:
            for r in range(wsz):
                r_params = [p for p in active_grad_params if self._shard_owner[id(p)] == r]
                if not r_params:
                    continue
                by_dt_dev: dict[tuple[torch.dtype, torch.device], list[torch.Tensor]] = defaultdict(list)
                for p in r_params:
                    by_dt_dev[(p.dtype, p.device)].append(p.data)
                self._rank_bcast_lists[r] = [
                    (dt, dv, sum(t.numel() for t in pack), pack)
                    for (dt, dv), t_list in by_dt_dev.items()
                    for pack in _broadcast_packs(t_list, self.broadcast_bucket_bytes)
                ]

        self._compiled_plan_key = plan_key

    @staticmethod
    def _rot_into(y_b: torch.Tensor, ax_rot: torch.Tensor, b_cnt: int, m_long: int, k: int, nb: int, bsz: int) -> torch.Tensor:
        rdt = ax_rot.dtype
        out_dt = y_b.dtype
        if nb == 1:
            yin = y_b.to(rdt) if rdt != out_dt else y_b
            if b_cnt == 1:
                return (yin[0] @ ax_rot[0]).to(out_dt).unsqueeze(0)
            return torch.bmm(yin, ax_rot).to(out_dt)
        yb = y_b.reshape(b_cnt, m_long, nb, bsz).permute(0, 2, 1, 3).reshape(b_cnt * nb, m_long, bsz)
        rot = torch.bmm(yb.to(rdt), ax_rot).to(out_dt).reshape(b_cnt, nb, m_long, bsz).permute(0, 2, 1, 3)
        return rot.reshape(b_cnt, m_long, k)

    @staticmethod
    def _rot_from(u_b: torch.Tensor, ax_rot: torch.Tensor, b_cnt: int, m_long: int, k: int, nb: int, bsz: int) -> torch.Tensor:
        rdt = ax_rot.dtype
        out_dt = u_b.dtype
        ax_t = ax_rot.transpose(1, 2)
        if nb == 1:
            uin = u_b.to(rdt) if rdt != out_dt else u_b
            if b_cnt == 1:
                return (uin[0] @ ax_t[0]).to(out_dt).unsqueeze(0)
            return torch.bmm(uin, ax_t).to(out_dt)
        ub = u_b.reshape(b_cnt, m_long, nb, bsz).permute(0, 2, 1, 3).reshape(b_cnt * nb, m_long, bsz)
        out = torch.bmm(ub.to(rdt), ax_t).to(out_dt).reshape(b_cnt, nb, m_long, bsz).permute(0, 2, 1, 3)
        return out.reshape(b_cnt, m_long, k)

    def _coalesced_model_wide_qr_prepass(self) -> dict[int, tuple[torch.Tensor | None, set[int]]]:
        pre_map: dict[int, tuple[torch.Tensor | None, set[int]]] = {}
        if not self.fast_qr:
            return pre_map

        qr_groups: dict[
            tuple[torch.device, torch.dtype, int],
            list[tuple[_MatrixBucketBank, list[int], list[int], torch.Tensor, torch.Tensor]],
        ] = defaultdict(list)
        for bank in self._mat_banks:
            if bank.dev.type != "cuda" or bank.bsz <= 64:
                continue
            grp = self.param_groups[bank.group_idx]
            p_step = int(bank.states[0]["step"]) + 1
            if p_step < 5:
                continue
            refresh_every = int(grp["basis_refresh"])
            ref_bank = [idx for idx, sl in enumerate(bank.slots) if (p_step - 1) % refresh_every == (sl % refresh_every)]
            if not ref_bank or len(ref_bank) > 16 or (len(ref_bank) * bank.m_long * bank.k > 2 * MAX_FAST_SUBBATCH_ELEMS):
                continue

            riemann_grad_mode = str(grp.get("riemann_grad_mode", "hidden"))
            spectral_mode = str(grp.get("spectral_mode", "ang_homotopy"))
            apply_riem = (riemann_grad_mode == "all2d") or (riemann_grad_mode == "hidden" and bank.kind == "hidden")
            need_rho_w = apply_riem or (not bank.is_lookup_or_lowrank and spectral_mode == "ang_homotopy")
            rho_w_all: torch.Tensor | None = None
            if need_rho_w:
                w_norms = torch.stack(_tensor_list_l2_norms_f32(bank.w_refs))
                rho_w_all = (w_norms / bank.w_init_vec).clamp_(min=0.5, max=32.0)

            r_cnt = len(ref_bank)
            m_long, nb, bsz = bank.m_long, bank.nb, bank.bsz
            y_g_ref = self._stack_oriented_grads(
                bank.params, bank.mat_shapes, bank.transposed_flags, ref_bank, m_long, bank.k, bank.dev, bank.sdtype
            )
            if apply_riem:
                assert rho_w_all is not None
                y_g_ref.mul_(rho_w_all[ref_bank].view(r_cnt, 1, 1))

            blk_idx = ref_bank if nb == 1 else [idx * nb + bi for idx in ref_bank for bi in range(nb)]
            yg_safe = y_g_ref
            yg_blk = (
                yg_safe
                if nb == 1
                else yg_safe.reshape(r_cnt, m_long, nb, bsz).permute(0, 2, 1, 3).reshape(r_cnt * nb, m_long, bsz)
            )
            grams_old = bank.gram[blk_idx]
            prev_tf32_q = torch.backends.cuda.matmul.allow_tf32
            if bank.is_ieee_fp32_rot and bank.dev.type == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = False
            try:
                grams_new = torch.baddbmm(grams_old, yg_blk.transpose(1, 2), yg_blk, beta=GRAM_BETA, alpha=1.0 - GRAM_BETA)
            finally:
                if bank.is_ieee_fp32_rot and bank.dev.type == "cuda":
                    torch.backends.cuda.matmul.allow_tf32 = prev_tf32_q
            bank.gram[blk_idx] = grams_new
            del y_g_ref, yg_safe, yg_blk

            qr_groups[(bank.dev, bank.sdtype, bsz)].append((bank, ref_bank, blk_idx, grams_new, bank.axis[blk_idx]))
            pre_map[id(bank)] = (rho_w_all, set(ref_bank))

        for (_dev_q, _sdt_q, bsz_q), entries in qr_groups.items():
            all_grams = torch.cat([e[3] for e in entries], dim=0)
            all_axes = torch.cat([e[4] for e in entries], dim=0)
            all_new_axes = _qr_axes_only(all_grams, all_axes, ieee_qr_check=self.ieee_qr_check, allow_gpu_scholqr2=True)
            off = 0
            for bank, ref_bank, blk_idx, g_sl, _ in entries:
                cnt_blk = g_sl.shape[0]
                ax_old = all_axes[off : off + cnt_blk]
                ax_new = all_new_axes[off : off + cnt_blk].to(bank.sdtype)
                off += cnt_blk
                bank.axis[blk_idx] = ax_new
                if bank.rdt != bank.sdtype:
                    bank.axis_rot[blk_idx] = ax_new.to(bank.rdt)

                r_cnt = len(ref_bank)
                # Contiguous runs (most importantly a single vocab table) can be read by view.
                ref_sel = slice(ref_bank[0],ref_bank[-1]+1) if ref_bank[-1]-ref_bank[0]+1 == r_cnt else ref_bank
                r_mraw = bank.exp_avg[ref_sel]
                r_vrots = bank.v_rot[ref_sel]
                cov_arg = bank._row_cov[blk_idx] if bank.is_sparse_cov else bank._dense_cov
                if bank.nb == 1:
                    bank.v_rot[ref_sel] = _schur_carry_transport_blocks(
                        r_mraw,
                        r_vrots,
                        ax_old,
                        ax_new,
                        cov_arg,
                        ieee_fp32=bank.is_ieee_fp32_rot,
                        rot_dtype=bank.rdt,
                    )
                else:
                    r_mb = r_mraw.reshape(r_cnt, bank.m_long, bank.nb, bsz_q).permute(0, 2, 1, 3).reshape(
                        cnt_blk, bank.m_long, bsz_q
                    )
                    r_vb = r_vrots.reshape(r_cnt, bank.m_long, bank.nb, bsz_q).permute(0, 2, 1, 3).reshape(
                        cnt_blk, bank.m_long, bsz_q
                    )
                    r_vnew = _schur_carry_transport_blocks(
                        r_mb,
                        r_vb,
                        ax_old,
                        ax_new,
                        cov_arg,
                        ieee_fp32=bank.is_ieee_fp32_rot,
                        rot_dtype=bank.rdt,
                    )
                    bank.v_rot[ref_sel] = r_vnew.reshape(r_cnt, bank.nb, bank.m_long, bsz_q).permute(0, 2, 1, 3).reshape(
                        r_cnt, bank.m_long, bank.k
                    )
                del r_mraw, r_vrots

        return pre_map

    def _step_fast_matrix_bank(
        self,
        bank: _MatrixBucketBank,
        group: dict,
        *,
        step_lr: float,
        gamma_env: float,
        delta_sum_acc: list[torch.Tensor],
        pre_rho_and_ref: tuple[torch.Tensor | None, set[int]] | None = None,
    ):
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        if bank.is_ieee_fp32_rot and bank.dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            self._step_fast_matrix_bank_impl(
                bank,
                group,
                step_lr=step_lr,
                gamma_env=gamma_env,
                delta_sum_acc=delta_sum_acc,
                pre_rho_and_ref=pre_rho_and_ref,
            )
        finally:
            if bank.is_ieee_fp32_rot and bank.dev.type == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    def _step_fast_matrix_bank_impl(
        self,
        bank: _MatrixBucketBank,
        group: dict,
        *,
        step_lr: float,
        gamma_env: float,
        delta_sum_acc: list[torch.Tensor],
        pre_rho_and_ref: tuple[torch.Tensor | None, set[int]] | None = None,
    ):
        b1, b2 = float(group["betas"][0]), float(group["betas"][1])
        eps = float(group["eps"])
        mode = str(group["mode"])
        alpha_fl = float(group["alpha_floor"])
        delta_pol = float(group["delta_polar"])
        nesterov_2d = bool(group.get("nesterov_2d", True))
        spectral_mode = str(group.get("spectral_mode", "ang_homotopy"))
        polar_kernel = str(group.get("polar_kernel", "monotone_s8"))
        riemann_grad_mode = str(group.get("riemann_grad_mode", "hidden"))
        refresh_every = int(group["basis_refresh"])

        prev_p_step = int(bank.states[0]["step"])
        p_step = prev_p_step + 1

        apply_riem = (riemann_grad_mode == "all2d") or (riemann_grad_mode == "hidden" and bank.kind == "hidden")
        need_rho_w = apply_riem or (not bank.is_lookup_or_lowrank and spectral_mode == "ang_homotopy")
        pre_ref_set: set[int] = set()
        if pre_rho_and_ref is not None:
            rho_w_all, pre_ref_set = pre_rho_and_ref
        else:
            rho_w_all = None
            if need_rho_w:
                w_norms = torch.stack(_tensor_list_l2_norms_f32(bank.w_refs))
                rho_w_all = (w_norms / bank.w_init_vec).clamp_(min=0.5, max=32.0)

        inv_bc2 = 1.0 / (1.0 - b2**p_step)
        inv_bc1 = 1.0 / ((1.0 - b1 ** (p_step + 1)) if nesterov_2d else (1.0 - b1**p_step))
        c_noise_d = (
            (
                (
                    ((1.0 - b1 * b1) ** 2)
                    + ((b1**4) * ((1.0 - b1) ** 2) * (1.0 - b1 ** (2 * (p_step - 1)))) / max(1e-12, 1.0 - b1 * b1)
                )
                / max(1e-12, (1.0 - b1 ** (p_step + 1)) ** 2)
            )
            if nesterov_2d
            else (((1.0 - b1) / (1.0 + b1)) * ((1.0 + b1**p_step) / max(1e-12, 1.0 - b1**p_step)))
        )

        cov_decay = (b1 * b1) / max(1e-15, b2)
        cov_alpha = ((1.0 - b1) ** 2) / max(1e-15, 1.0 - b2)
        m_long, k, nb, bsz = bank.m_long, bank.k, bank.nb, bank.bsz
        mid_k = (k - 1) // 2

        for s, e, sub_slots in bank.sub_ranges:
            b_sub = e - s
            y_g = self._stack_oriented_grads(
                bank.params, bank.mat_shapes, bank.transposed_flags, range(s, e), m_long, k, bank.dev, bank.sdtype
            )

            rho_sub = None if rho_w_all is None else rho_w_all[s:e]
            if apply_riem:
                assert rho_sub is not None
                y_g.mul_(rho_sub.view(b_sub, 1, 1))

            ax_fp32_sub = bank.axis[s * nb : e * nb]
            ax_rot_sub = bank.axis_rot[s * nb : e * nb]
            gram_sub = bank.gram[s * nb : e * nb]
            exp_sub = bank.exp_avg[s:e]
            vrot_sub = bank.v_rot[s:e]

            pre_loc = [loc_i for loc_i in range(b_sub) if (s + loc_i) in pre_ref_set] if pre_ref_set else []
            if pre_loc:
                non_loc = [loc_i for loc_i in range(b_sub) if (s + loc_i) not in pre_ref_set]
                if non_loc:
                    n_cnt = len(non_loc)
                    n_blk = non_loc if nb == 1 else [loc_i * nb + bi for loc_i in non_loc for bi in range(nb)]
                    yg_non = y_g[non_loc]
                    yg_blk = (
                        yg_non
                        if nb == 1
                        else yg_non.reshape(n_cnt, m_long, nb, bsz).permute(0, 2, 1, 3).reshape(n_cnt * nb, m_long, bsz)
                    )
                    g_old_n = gram_sub[n_blk]
                    g_new_n = torch.baddbmm(g_old_n, yg_blk.transpose(1, 2), yg_blk, beta=GRAM_BETA, alpha=1.0 - GRAM_BETA)
                    gram_sub[n_blk] = g_new_n
                    del yg_blk
                g_rot = self._rot_into(y_g, ax_rot_sub, b_sub, m_long, k, nb, bsz)
            else:
                ref_local = [
                    loc_i
                    for loc_i, sl in enumerate(sub_slots)
                    if (p_step == 1) or ((p_step - 1) % refresh_every == (sl % refresh_every))
                ]
                yg_blk = (
                    y_g
                    if nb == 1
                    else y_g.reshape(b_sub, m_long, nb, bsz).permute(0, 2, 1, 3).reshape(b_sub * nb, m_long, bsz)
                )
                if b_sub == 1 and nb == 1:
                    grams_new = torch.addmm(gram_sub[0], yg_blk[0].T, yg_blk[0], beta=GRAM_BETA, alpha=1.0 - GRAM_BETA).unsqueeze_(0)
                else:
                    grams_new = torch.baddbmm(gram_sub, yg_blk.transpose(1, 2), yg_blk, beta=GRAM_BETA, alpha=1.0 - GRAM_BETA)
                gram_sub.copy_(grams_new)
                del yg_blk, grams_new

                allow_fast = self.fast_qr and p_step >= 5
                if ref_local:
                    r_cnt = len(ref_local)
                    if r_cnt == b_sub:
                        ax_old_sub = ax_fp32_sub.clone() if prev_p_step >= 1 else None
                        r_axes_new = _qr_axes_only(gram_sub, ax_fp32_sub, ieee_qr_check=self.ieee_qr_check, allow_gpu_scholqr2=allow_fast)
                        ax_fp32_sub.copy_(r_axes_new)
                        if bank.rdt != bank.sdtype:
                            ax_rot_sub.copy_(r_axes_new)
                        if prev_p_step >= 1:
                            assert ax_old_sub is not None
                            cov_arg = bank._row_cov[s * nb : e * nb] if bank.is_sparse_cov else bank._dense_cov
                            if nb == 1:
                                vrot_sub.copy_(
                                    _schur_carry_transport_blocks(
                                        exp_sub,
                                        vrot_sub,
                                        ax_old_sub,
                                        r_axes_new,
                                        cov_arg,
                                        ieee_fp32=bank.is_ieee_fp32_rot,
                                        rot_dtype=bank.rdt,
                                    )
                                )
                            else:
                                r_mb = exp_sub.reshape(b_sub, m_long, nb, bsz).permute(0, 2, 1, 3).reshape(b_sub * nb, m_long, bsz)
                                r_vb = vrot_sub.reshape(b_sub, m_long, nb, bsz).permute(0, 2, 1, 3).reshape(b_sub * nb, m_long, bsz)
                                r_vnew = _schur_carry_transport_blocks(
                                    r_mb,
                                    r_vb,
                                    ax_old_sub,
                                    r_axes_new,
                                    cov_arg,
                                    ieee_fp32=bank.is_ieee_fp32_rot,
                                    rot_dtype=bank.rdt,
                                )
                                vrot_sub.copy_(r_vnew.reshape(b_sub, nb, m_long, bsz).permute(0, 2, 1, 3).reshape(b_sub, m_long, k))
                    else:
                        blk_idx = ref_local if nb == 1 else [loc_i * nb + bi for loc_i in ref_local for bi in range(nb)]
                        r_axes_prev = ax_fp32_sub[blk_idx]
                        r_axes_new = _qr_axes_only(gram_sub[blk_idx], r_axes_prev, ieee_qr_check=self.ieee_qr_check, allow_gpu_scholqr2=allow_fast)
                        ax_fp32_sub[blk_idx] = r_axes_new
                        if bank.rdt != bank.sdtype:
                            ax_rot_sub[blk_idx] = r_axes_new.to(bank.rdt)
                        if prev_p_step >= 1:
                            r_mraw = exp_sub[ref_local]
                            r_vrots = vrot_sub[ref_local]
                            cov_arg = bank._row_cov[s * nb : e * nb][blk_idx] if bank.is_sparse_cov else bank._dense_cov
                            if nb == 1:
                                vrot_sub[ref_local] = _schur_carry_transport_blocks(
                                    r_mraw,
                                    r_vrots,
                                    r_axes_prev,
                                    r_axes_new,
                                    cov_arg,
                                    ieee_fp32=bank.is_ieee_fp32_rot,
                                    rot_dtype=bank.rdt,
                                )
                            else:
                                r_mb = r_mraw.reshape(r_cnt, m_long, nb, bsz).permute(0, 2, 1, 3).reshape(r_cnt * nb, m_long, bsz)
                                r_vb = r_vrots.reshape(r_cnt, m_long, nb, bsz).permute(0, 2, 1, 3).reshape(r_cnt * nb, m_long, bsz)
                                r_vnew = _schur_carry_transport_blocks(
                                    r_mb,
                                    r_vb,
                                    r_axes_prev,
                                    r_axes_new,
                                    cov_arg,
                                    ieee_fp32=bank.is_ieee_fp32_rot,
                                    rot_dtype=bank.rdt,
                                )
                                vrot_sub[ref_local] = r_vnew.reshape(r_cnt, nb, m_long, bsz).permute(0, 2, 1, 3).reshape(r_cnt, m_long, k)

                g_rot = self._rot_into(y_g, ax_rot_sub, b_sub, m_long, k, nb, bsz)

            b1_eff = (b1 * b1) if nesterov_2d else b1
            m_prev_rot = (
                self._rot_into(exp_sub, ax_rot_sub, b_sub, m_long, k, nb, bsz)
                if prev_p_step >= 1
                else None
            )
            hits: torch.Tensor | None = None
            if bank.is_sparse_cov:
                assert bank._row_cov is not None
                cov_sub = bank._row_cov[s * nb : e * nb]
                if nb == 1:
                    hits = y_g.ne(0).any(dim=-1, keepdim=True).to(dtype=cov_sub.dtype)
                else:
                    hits = (
                        y_g.reshape(b_sub, m_long, nb, bsz)
                        .permute(0, 2, 1, 3)
                        .reshape(b_sub * nb, m_long, bsz)
                        .ne(0)
                        .any(dim=-1, keepdim=True)
                        .to(dtype=cov_sub.dtype)
                    )
            exp_sub.lerp_(y_g, 1.0 - b1)
            del y_g

            if m_prev_rot is not None:
                cov_prev_sub = bank._row_cov[s * nb : e * nb] if bank.is_sparse_cov else bank._dense_cov
                _enforce_rotated_moment_realizability(vrot_sub, m_prev_rot, cov_prev_sub, nb=nb, bsz=bsz)
                m_rot = m_prev_rot.mul_(b1_eff).add_(g_rot, alpha=1.0 - b1_eff).mul_(inv_bc1)
                del m_prev_rot
            else:
                m_rot = g_rot.clone()

            if bank.is_sparse_cov:
                assert bank._row_cov is not None and hits is not None
                cov_sub = bank._row_cov[s * nb : e * nb]
                rc_cap = 1e300 if cov_sub.dtype == torch.float64 else 1e38
                cov_sub.mul_(_default_scalar(cov_decay)).add_(hits, alpha=cov_alpha).clamp_(max=rc_cap)
                del hits

            w_refs_sub = bank.w_refs[s:e]
            if bank.is_lookup_or_lowrank:
                vrot_sub.mul_(_default_scalar(b2)).addcmul_(g_rot, g_rot, value=1.0 - b2)
                v_denom = torch.mul(vrot_sub, inv_bc2, out=g_rot).sqrt_().add_(eps)
                del g_rot
                u_rot = m_rot.div_(v_denom)
                del v_denom
                u_oriented = self._rot_from(u_rot, ax_rot_sub, b_sub, m_long, k, nb, bsz)
                del u_rot
            else:
                y_safe, t_norm, eff_delta = _prewhiten_and_homotopy(
                    m_rot,
                    vrot_sub,
                    g_rot,
                    rho_sub,
                    b2=b2,
                    inv_bc2=inv_bc2,
                    eps=eps,
                    alpha_fl=alpha_fl,
                    mid_k=mid_k,
                    k_float=float(k),
                    c_noise_d=c_noise_d,
                    delta_pol=delta_pol,
                    gamma_env=float(gamma_env),
                    aspect_sc=bank.aspect_sc,
                    spectral_mode=spectral_mode,
                    yg_fin=None,
                )
                del g_rot, m_rot

                if self.gram_fused_polar and nb == 1 and m_long >= k:
                    u_oriented = _gram_coupled_basis_fused_polar(
                        y_safe, t_norm, ax_fp32_sub.transpose(1, 2), delta=eff_delta, polar_kernel=polar_kernel
                    )
                    del y_safe
                else:
                    u_rot = _damped_polar_batched_bf16(y_safe, t_norm, delta=eff_delta, polar_kernel=polar_kernel)
                    del y_safe
                    u_oriented = self._rot_from(u_rot, ax_rot_sub, b_sub, m_long, k, nb, bsz)
                    del u_rot
                delta_sum_acc.append(eff_delta.detach().float().reshape(b_sub))

            wd_p = float(group["weight_decay"]) if bank.allow_wd else 0.0
            upd_views = [
                (u_oriented[loc_i].T if bank.transposed_flags[s + loc_i] else u_oriented[loc_i]).reshape_as(
                    bank.params[s + loc_i]
                )
                for loc_i in range(b_sub)
            ]
            if bank.has_anchor and mode == "finetune" and bank.anchors is not None:
                upd_clones = [uv.clone() for uv in upd_views]
                if wd_p > 0.0:
                    for loc_i in range(b_sub):
                        upd_clones[loc_i].add_(
                            (w_refs_sub[loc_i] - bank.anchors[s + loc_i]).mul_(wd_p)
                        )
                torch._foreach_add_(w_refs_sub, upd_clones, alpha=-step_lr)
                del upd_clones
            else:
                if wd_p > 0.0:
                    torch._foreach_mul_(w_refs_sub, _wd_factor(step_lr, wd_p, bank.sdtype))
                torch._foreach_add_(w_refs_sub, upd_views, alpha=-step_lr)

            if bank.has_master:
                torch._foreach_copy_(bank.p_datas[s:e], w_refs_sub)
            del u_oriented, upd_views

            for idx in range(s, e):
                bank.states[idx]["step"] = p_step

        if not bank.is_sparse_cov:
            bank._dense_cov = min(1e300, cov_decay * bank._dense_cov + cov_alpha)
            for st_i in bank.states:
                st_i["_dense_cov"] = bank._dense_cov

    def _step_matrix_param_fallback(
        self,
        p: torch.Tensor,
        grad_s: torch.Tensor,
        st: dict,
        topo: dict,
        group: dict,
        *,
        wd_p: float,
        step_lr: float,
        gamma_env: float,
        delta_sum_acc: list[torch.Tensor],
    ):
        """Fallback path for grouped/depthwise convolutions (`num_groups > 1`), non-uniform blocks, or `k > max_polar_block`."""
        is_ieee = str(topo["kind"]) in ("embed", "lookup", "head")
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        if is_ieee and p.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            self._step_matrix_param_fallback_impl(
                p,
                grad_s,
                st,
                topo,
                group,
                wd_p=wd_p,
                step_lr=step_lr,
                gamma_env=gamma_env,
                delta_sum_acc=delta_sum_acc,
                is_ieee=is_ieee,
            )
        finally:
            if is_ieee and p.is_cuda:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    def _step_matrix_param_fallback_impl(
        self,
        p: torch.Tensor,
        grad_s: torch.Tensor,
        st: dict,
        topo: dict,
        group: dict,
        *,
        wd_p: float,
        step_lr: float,
        gamma_env: float,
        delta_sum_acc: list[torch.Tensor],
        is_ieee: bool,
    ):
        b1, b2 = float(group["betas"][0]), float(group["betas"][1])
        eps = float(group["eps"])
        mode = str(group["mode"])
        alpha_fl = float(group["alpha_floor"])
        delta_pol = float(group["delta_polar"])
        nesterov_2d = bool(group.get("nesterov_2d", True))
        spectral_mode = str(group.get("spectral_mode", "ang_homotopy"))
        polar_kernel = str(group.get("polar_kernel", "monotone_s8"))
        riemann_grad_mode = str(group.get("riemann_grad_mode", "hidden"))
        max_pol_blk = int(group["max_polar_block"])
        refresh_every = int(group["basis_refresh"])

        num_g = int(topo["num_groups"])
        m, n = topo["mat_shape"]
        tr = bool(topo["transposed"])
        m_long, k = int(topo["m_long"]), int(topo["k"])
        slot = int(topo["slot"])
        blocks = topo["blocks"]
        uniform_blocks = bool(topo["uniform_blocks"])
        rdt = grad_s.dtype if is_ieee else _rotation_compute_dtype(p.device, grad_s.dtype, self.bf16_rotations)
        is_sparse_fb = (str(topo["kind"]) in ("embed", "lookup")) and (not tr)

        w_ref = p.data if st.get("master_param") is None else st["master_param"]
        apply_riem = (riemann_grad_mode == "all2d") or (riemann_grad_mode == "hidden" and topo["kind"] == "hidden")
        rho_w_t: torch.Tensor | None = None
        if apply_riem or (topo["kind"] == "hidden" and spectral_mode == "ang_homotopy"):
            w_init = max(1e-8, float(st.get("init_w_norm", 0.025 * math.sqrt(float(max(1, p.numel()))))))
            rho_w_t = (_tensor_list_l2_norms_f32([w_ref])[0] / w_init).clamp_(min=0.5, max=32.0)
        if apply_riem:
            assert rho_w_t is not None
            grad_s = (grad_s.float() * rho_w_t).to(dtype=grad_s.dtype)
        grad_3d = grad_s.reshape(num_g, m, n)
        y_g_3d = grad_3d.transpose(1, 2) if tr else grad_3d

        prev_p_step = int(st["step"])
        p_step = prev_p_step + 1
        st["step"] = p_step
        do_refresh = (p_step == 1) or ((p_step - 1) % refresh_every == (slot % refresh_every))
        allow_fast_fb = self.fast_qr and p_step >= 5
        cov_decay = (b1 * b1) / max(1e-15, b2)
        cov_alpha = ((1.0 - b1) ** 2) / max(1e-15, 1.0 - b2)
        cov_prev = min(1e300, float(st.get("_dense_cov", _closed_form_dense_cov(prev_p_step, b1, b2))))
        tot_b = num_g * len(blocks)
        rc_fb_dt = torch.float64 if st["v_rot"].dtype == torch.float64 else torch.float32
        rc_fb_cap = 1e300 if rc_fb_dt == torch.float64 else 1e38
        if is_sparse_fb:
            rc_fb = st.get("_row_cov")
            if not torch.is_tensor(rc_fb) or rc_fb.shape != (tot_b, m_long, 1) or rc_fb.dtype != rc_fb_dt:
                if torch.is_tensor(rc_fb) and rc_fb.shape == (tot_b, m_long, 1):
                    rc_fb = rc_fb.to(device=p.device, dtype=rc_fb_dt).clamp(min=0.0, max=rc_fb_cap)
                else:
                    rc_fb = torch.zeros((tot_b, m_long, 1), device=p.device, dtype=rc_fb_dt)
                    if prev_p_step > 0:
                        c_init = min(float(_closed_form_dense_cov(prev_p_step, b1, b2)), rc_fb_cap)
                        vr_prev = st["v_rot"].reshape(num_g, m_long, k)
                        if uniform_blocks:
                            nb_u, bsz_u = len(blocks), int(blocks[0])
                            act_u = (
                                vr_prev.reshape(num_g, m_long, nb_u, bsz_u)
                                .permute(0, 2, 1, 3)
                                .reshape(tot_b, m_long, bsz_u)
                                .abs()
                                .amax(dim=-1, keepdim=True)
                                > 0
                            )
                            rc_fb.copy_(torch.where(act_u, c_init, 0.0))
                        else:
                            col_o = 0
                            bi_flat = 0
                            for bsz_i in blocks:
                                for gi in range(num_g):
                                    act_i = vr_prev[gi, :, col_o : col_o + bsz_i].abs().amax(dim=-1, keepdim=True) > 0
                                    rc_fb[bi_flat].copy_(torch.where(act_i, c_init, 0.0))
                                    bi_flat += 1
                                col_o += bsz_i
                st["_row_cov"] = rc_fb

        exp_avg = st["exp_avg"]
        e_prev_3d = exp_avg.reshape(num_g, m, n).transpose(1, 2) if tr else exp_avg.reshape(num_g, m, n)
        bc2 = 1.0 - b2**p_step
        bc1 = (1.0 - b1 ** (p_step + 1)) if nesterov_2d else (1.0 - b1**p_step)
        inv_bc1 = 1.0 / bc1
        b1_eff = (b1 * b1) if nesterov_2d else b1

        v_rot_3d = st["v_rot"].view(num_g, m_long, k)
        yg_safe = y_g_3d
        cov_dec_fb = _default_scalar(cov_decay)

        if uniform_blocks and len(blocks) == 1:
            g_new = torch.baddbmm(st["gram"], yg_safe.transpose(1, 2), yg_safe, beta=GRAM_BETA, alpha=1.0 - GRAM_BETA)
            st["gram"].copy_(g_new)
            cov_arg = st["_row_cov"] if is_sparse_fb else cov_prev
            if do_refresh:
                ax_old = st["axis"]
                ax_new = _qr_axes_only(st["gram"], ax_old, ieee_qr_check=self.ieee_qr_check, allow_gpu_scholqr2=allow_fast_fb)
                st["axis"] = ax_new
                if prev_p_step >= 1:
                    v_rot_3d.copy_(
                        _schur_carry_transport_blocks(
                            e_prev_3d, v_rot_3d, ax_old, ax_new, cov_arg, ieee_fp32=is_ieee, rot_dtype=rdt
                        )
                    )
            ax_r = st["axis"].to(rdt)
            g_rot_3d = torch.bmm(y_g_3d.to(rdt), ax_r).to(y_g_3d.dtype)
            if prev_p_step >= 1:
                m_rot_3d = torch.bmm(e_prev_3d.to(rdt), ax_r).to(y_g_3d.dtype)
                _enforce_rotated_moment_realizability(v_rot_3d, m_rot_3d, cov_arg)
                m_rot_3d.mul_(b1_eff).add_(g_rot_3d, alpha=1.0 - b1_eff).mul_(inv_bc1)
            else:
                m_rot_3d = g_rot_3d.clone()
            if is_sparse_fb:
                hits_fb = y_g_3d.ne(0).any(dim=-1, keepdim=True).to(dtype=rc_fb_dt)
                st["_row_cov"].mul_(cov_dec_fb).add_(hits_fb, alpha=cov_alpha).clamp_(max=rc_fb_cap)
        elif uniform_blocks:
            nb, bsz = len(blocks), blocks[0]
            yg_b = yg_safe.reshape(num_g, m_long, nb, bsz).permute(0, 2, 1, 3).reshape(num_g * nb, m_long, bsz)
            g_new = torch.baddbmm(st["gram"], yg_b.transpose(1, 2), yg_b, beta=GRAM_BETA, alpha=1.0 - GRAM_BETA)
            st["gram"].copy_(g_new)
            cov_arg = st["_row_cov"] if is_sparse_fb else cov_prev
            if do_refresh:
                ax_old = st["axis"]
                ax_new = _qr_axes_only(st["gram"], ax_old, ieee_qr_check=self.ieee_qr_check, allow_gpu_scholqr2=allow_fast_fb)
                st["axis"] = ax_new
                if prev_p_step >= 1:
                    mb = e_prev_3d.reshape(num_g, m_long, nb, bsz).permute(0, 2, 1, 3).reshape(num_g * nb, m_long, bsz)
                    vb = v_rot_3d.reshape(num_g, m_long, nb, bsz).permute(0, 2, 1, 3).reshape(num_g * nb, m_long, bsz)
                    vn = _schur_carry_transport_blocks(mb, vb, ax_old, ax_new, cov_arg, ieee_fp32=is_ieee, rot_dtype=rdt)
                    v_rot_3d.copy_(vn.reshape(num_g, nb, m_long, bsz).permute(0, 2, 1, 3).reshape(num_g, m_long, k))
            ax_r = st["axis"].to(rdt)
            g_rot_3d = (
                torch.bmm(y_g_3d.reshape(num_g, m_long, nb, bsz).permute(0, 2, 1, 3).reshape(num_g * nb, m_long, bsz).to(rdt), ax_r)
                .to(y_g_3d.dtype)
                .reshape(num_g, nb, m_long, bsz)
                .permute(0, 2, 1, 3)
                .reshape(num_g, m_long, k)
            )
            if prev_p_step >= 1:
                m_rot_3d = (
                    torch.bmm(e_prev_3d.reshape(num_g, m_long, nb, bsz).permute(0, 2, 1, 3).reshape(num_g * nb, m_long, bsz).to(rdt), ax_r)
                    .to(y_g_3d.dtype)
                    .reshape(num_g, nb, m_long, bsz)
                    .permute(0, 2, 1, 3)
                    .reshape(num_g, m_long, k)
                )
                _enforce_rotated_moment_realizability(v_rot_3d, m_rot_3d, cov_arg, nb=nb, bsz=bsz)
                m_rot_3d.mul_(b1_eff).add_(g_rot_3d, alpha=1.0 - b1_eff).mul_(inv_bc1)
            else:
                m_rot_3d = g_rot_3d.clone()
            if is_sparse_fb:
                hits_fb = (
                    y_g_3d.reshape(num_g, m_long, nb, bsz)
                    .permute(0, 2, 1, 3)
                    .reshape(num_g * nb, m_long, bsz)
                    .ne(0)
                    .any(dim=-1, keepdim=True)
                    .to(dtype=rc_fb_dt)
                )
                st["_row_cov"].mul_(cov_dec_fb).add_(hits_fb, alpha=cov_alpha).clamp_(max=rc_fb_cap)
        else:
            col_off = 0
            g_parts, m_parts = [], []
            for b_idx, bsz in enumerate(blocks):
                yg_sub = yg_safe[:, :, col_off : col_off + bsz]
                gram_sub = st[f"gram_{b_idx}"]
                ax_old = st[f"axis_{b_idx}"]
                g_new = torch.baddbmm(gram_sub, yg_sub.transpose(1, 2), yg_sub, beta=GRAM_BETA, alpha=1.0 - GRAM_BETA)
                gram_sub.copy_(g_new)
                rc_sl = st["_row_cov"][b_idx * num_g : (b_idx + 1) * num_g] if is_sparse_fb else cov_prev
                v_sub = v_rot_3d[:, :, col_off : col_off + bsz]
                if do_refresh:
                    ax_new = _qr_axes_only(gram_sub, ax_old, ieee_qr_check=self.ieee_qr_check, allow_gpu_scholqr2=allow_fast_fb)
                    st[f"axis_{b_idx}"] = ax_new
                    if prev_p_step >= 1:
                        v_sub.copy_(
                            _schur_carry_transport_blocks(
                                e_prev_3d[:, :, col_off : col_off + bsz],
                                v_sub,
                                ax_old,
                                ax_new,
                                rc_sl,
                                ieee_fp32=is_ieee,
                                rot_dtype=rdt,
                            )
                        )
                ax_r = st[f"axis_{b_idx}"].to(rdt)
                g_sub = torch.bmm(y_g_3d[:, :, col_off : col_off + bsz].to(rdt), ax_r).to(y_g_3d.dtype)
                if prev_p_step >= 1:
                    m_sub = torch.bmm(e_prev_3d[:, :, col_off : col_off + bsz].to(rdt), ax_r).to(y_g_3d.dtype)
                    _enforce_rotated_moment_realizability(v_sub, m_sub, rc_sl)
                    m_sub.mul_(b1_eff).add_(g_sub, alpha=1.0 - b1_eff).mul_(inv_bc1)
                else:
                    m_sub = g_sub.clone()
                g_parts.append(g_sub)
                m_parts.append(m_sub)
                if is_sparse_fb:
                    assert torch.is_tensor(rc_sl)
                    hits_sub = y_g_3d[:, :, col_off : col_off + bsz].ne(0).any(dim=-1, keepdim=True).to(dtype=rc_fb_dt)
                    rc_sl.mul_(cov_dec_fb).add_(hits_sub, alpha=cov_alpha).clamp_(max=rc_fb_cap)
                col_off += bsz
            g_rot_3d = torch.cat(g_parts, dim=-1)
            m_rot_3d = torch.cat(m_parts, dim=-1)

        exp_avg.lerp_(grad_3d.reshape_as(exp_avg), 1.0 - b1)
        if not is_sparse_fb:
            st["_dense_cov"] = min(1e300, cov_decay * cov_prev + cov_alpha)

        v_rot_3d.mul_(_default_scalar(b2)).addcmul_(g_rot_3d, g_rot_3d, value=1.0 - b2)
        v_hat_3d = v_rot_3d / bc2
        x_snr_3d = m_rot_3d / v_hat_3d.sqrt().add_(eps)

        is_lookup_or_lowrank = topo["kind"] in ("lookup", "embed", "head")
        if is_lookup_or_lowrank:
            u_rot_3d = x_snr_3d
        else:
            c_hat = v_hat_3d.mean(dim=1, keepdim=True)
            mid_k = (k - 1) // 2
            c_med = c_hat.sort(dim=-1, stable=True).values[..., mid_k : mid_k + 1]
            den_fb = c_hat + alpha_fl * c_med
            tiny_fb = torch.finfo(c_hat.dtype).tiny
            w_col = torch.where(den_fb > 0.0, c_hat / den_fb.clamp_min(tiny_fb), torch.zeros_like(c_hat)).sqrt()
            y_safe = x_snr_3d * w_col
            t_norm = _safe_frobenius_norm_batched(x_snr_3d) * float(topo.get("aspect_scale", 1.0))
            c_noise_d = (
                (
                    (
                        ((1.0 - b1 * b1) ** 2)
                        + ((b1**4) * ((1.0 - b1) ** 2) * (1.0 - b1 ** (2 * (p_step - 1)))) / max(1e-12, 1.0 - b1 * b1)
                    )
                    / max(1e-12, (1.0 - b1 ** (p_step + 1)) ** 2)
                )
                if nesterov_2d
                else (((1.0 - b1) / (1.0 + b1)) * ((1.0 + b1**p_step) / max(1e-12, 1.0 - b1**p_step)))
            )
            mean_x_sq = x_snr_3d.float().square().mean(dim=(-2, -1))
            mean_wc_sq = w_col.float().square().mean(dim=(-2, -1))
            rho_noise = ((1.0 - mean_x_sq) / max(1e-12, 1.0 - c_noise_d)).clamp(min=0.05, max=1.0)
            lam_snr = torch.sqrt((c_noise_d * mean_wc_sq * rho_noise).clamp(min=1e-30))
            s_rms_y = (_safe_frobenius_norm_batched(y_safe).reshape(num_g) / math.sqrt(float(k))).clamp(min=1e-30)
            d_snr = (lam_snr / s_rms_y).clamp(min=0.015, max=1.0)
            if spectral_mode == "dyad_snr":
                eff_d = d_snr
            elif spectral_mode == "temp_homotopy":
                eff_d = d_snr + (delta_pol - d_snr).clamp(min=0.0) * max(0.0, min(1.0, float(gamma_env)))
            elif spectral_mode == "ang_homotopy":
                assert rho_w_t is not None
                tau_ang_t = (float(gamma_env) / rho_w_t.clamp(min=1.0)).clamp(min=0.0, max=1.0)
                eff_d = d_snr + (delta_pol - d_snr).clamp(min=0.0) * tau_ang_t
            else:
                eff_d = torch.full((num_g,), delta_pol, device=p.device, dtype=torch.float32)

            chunks = _partition_short_dim(k, max_block=max_pol_blk)
            if len(chunks) == 1 and m_long >= k:
                u_rot_3d = _damped_polar_batched_bf16(y_safe, t_norm, delta=eff_d, polar_kernel=polar_kernel)
            else:
                u_rot_3d = torch.empty_like(y_safe)
                for gi in range(num_g):
                    off = 0
                    for c_sz in chunks:
                        yc = y_safe[gi, :, off : off + c_sz]
                        tn = _safe_frobenius_norm(x_snr_3d[gi, :, off : off + c_sz]) * float(topo.get("aspect_scale", 1.0))
                        if m_long >= c_sz:
                            u_rot_3d[gi, :, off : off + c_sz] = _damped_polar_chunk_bf16(yc, tn, delta=eff_d[gi], polar_kernel=polar_kernel)
                        else:
                            u_rot_3d[gi, :, off : off + c_sz] = _damped_polar_chunk_bf16(yc.T, tn, delta=eff_d[gi], polar_kernel=polar_kernel).T
                        off += c_sz
            delta_sum_acc.append(eff_d.mean().reshape(1))

        if uniform_blocks and len(blocks) == 1:
            u_ori_3d = torch.bmm(u_rot_3d.to(rdt), st["axis"].to(rdt).transpose(1, 2)).to(u_rot_3d.dtype)
        elif uniform_blocks:
            nb, bsz = len(blocks), blocks[0]
            u_ori_3d = (
                torch.bmm(
                    u_rot_3d.reshape(num_g, m_long, nb, bsz).permute(0, 2, 1, 3).reshape(num_g * nb, m_long, bsz).to(rdt),
                    st["axis"].to(rdt).transpose(1, 2),
                )
                .to(u_rot_3d.dtype)
                .reshape(num_g, nb, m_long, bsz)
                .permute(0, 2, 1, 3)
                .reshape(num_g, m_long, k)
            )
        else:
            col_off = 0
            u_parts = []
            for b_idx, bsz in enumerate(blocks):
                u_parts.append(
                    torch.bmm(u_rot_3d[:, :, col_off : col_off + bsz].to(rdt), st[f"axis_{b_idx}"].to(rdt).transpose(1, 2)).to(u_rot_3d.dtype)
                )
                col_off += bsz
            u_ori_3d = torch.cat(u_parts, dim=-1)

        upd = (u_ori_3d.transpose(1, 2) if tr else u_ori_3d).reshape_as(w_ref)
        if wd_p > 0.0:
            if mode == "finetune" and "anchor" in st:
                upd = upd + wd_p * (w_ref - st["anchor"])
                w_ref.add_(upd, alpha=-step_lr)
            else:
                w_ref.mul_(_wd_factor(step_lr, wd_p, w_ref.dtype))
                w_ref.add_(upd, alpha=-step_lr)
        else:
            w_ref.add_(upd, alpha=-step_lr)
        if st.get("master_param") is not None:
            p.data.copy_(w_ref)

    def _step_fast_vector_bank(self, vbank: _VectorBucketBank, group: dict, *, step_lr_vec: float):
        b1, b2 = float(group["betas"][0]), float(group["betas"][1])
        eps = float(group["eps"])
        mode = str(group["mode"])
        wd_p = float(group["weight_decay"]) if vbank.allow_wd else 0.0
        v_lr_m = float(group.get("bias_lr_mult", 1.0)) if vbank.is_bias else 1.0
        prev_ps = int(vbank.states[0]["step"])
        ps = prev_ps + 1

        raw_v_grads = [
            p.grad.detach() if p.grad.dtype == vbank.sdtype else p.grad.detach().to(vbank.sdtype)
            for p in vbank.params
        ]
        torch._foreach_lerp_(vbank.exp_avgs, raw_v_grads, 1.0-b1)
        torch._foreach_mul_(vbank.exp_avg_sqs, _default_scalar(b2))
        torch._foreach_addcmul_(vbank.exp_avg_sqs, raw_v_grads, raw_v_grads, value=1.0-b2)
        del raw_v_grads

        eff_vec_lr = float(step_lr_vec) * v_lr_m
        bc1 = 1.0 - b1**ps
        bc2 = 1.0 - b2**ps
        v_denoms = torch._foreach_sqrt(torch._foreach_div(vbank.exp_avg_sqs, bc2))
        torch._foreach_add_(v_denoms, eps)
        m_hats = torch._foreach_div(vbank.exp_avgs, bc1)
        upds = torch._foreach_div(m_hats, v_denoms)
        del m_hats, v_denoms

        if vbank.has_anchor and mode == "finetune" and vbank.anchors is not None:
            if wd_p > 0.0:
                diffs = torch._foreach_sub(vbank.w_refs, vbank.anchors)
                torch._foreach_mul_(diffs, wd_p)
                torch._foreach_add_(upds, diffs)
                del diffs
            torch._foreach_add_(vbank.w_refs, upds, alpha=-eff_vec_lr)
        else:
            if wd_p > 0.0:
                torch._foreach_mul_(vbank.w_refs, _wd_factor(eff_vec_lr, wd_p, vbank.sdtype))
            torch._foreach_add_(vbank.w_refs, upds, alpha=-eff_vec_lr)
        del upds

        if vbank.has_master:
            torch._foreach_copy_(vbank.p_datas, vbank.w_refs)
        for st_v in vbank.states:
            st_v["step"] = ps

    def _dist_info(self) -> tuple[bool, int, int]:
        if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
            return False, 1, 0
        wsz = (
            torch.distributed.get_world_size(self.process_group)
            if self.process_group is not None
            else torch.distributed.get_world_size()
        )
        if wsz <= 1:
            return False, 1, 0
        my_rank = (
            torch.distributed.get_rank(self.process_group)
            if self.process_group is not None
            else torch.distributed.get_rank()
        )
        return bool(self.ddp_shard), int(wsz), int(my_rank)

    @property
    def is_sharded(self) -> bool:
        return self._dist_info()[0]

    @property
    def current_lr(self) -> float:
        return float(self.param_groups[0]["lr"]) if self.param_groups else 0.0

    def audit_roles(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = defaultdict(lambda: {"count": 0, "numel": 0, "names": []})
        seen: set[int] = set()
        for grp in self.param_groups:
            for p in grp["params"]:
                pid = id(p)
                if pid in seen:
                    continue
                if not (p.requires_grad or p.grad is not None or (p in self.state and len(self.state[p]) > 0)):
                    continue
                seen.add(pid)
                topo = self._topology.get(pid, {"kind": "vector"})
                kind = str(topo.get("kind", "vector"))
                name = self._param_meta.get(pid, ("", 1, False, False, False, True))[0]
                rec = out[kind]
                rec["count"] += 1
                rec["numel"] += int(p.numel())
                if name:
                    rec["names"].append(name)
        return dict(out)

    def audit_summary(self) -> dict[str, Any]:
        roles = self.audit_roles()
        grp0 = self.param_groups[0] if self.param_groups else {}
        return {
            "method": "adapolar",
            "engine": "adapolar (Pure-Spatial Schur-Carry + 2-GEMM Monotone-S8 + sCholQR2)",
            "max_basis_block": int(grp0.get("max_basis_block", MAX_BASIS_BLOCK)),
            "io_max_basis_block": grp0.get("io_max_basis_block", MAX_BASIS_BLOCK),
            "is_sharded": self.is_sharded,
            "roles": {
                k: {"count": v["count"], "numel": v["numel"], "sample": v["names"][:3]}
                for k, v in roles.items()
            },
        }

    def dual_state_dict(self) -> dict[str, Any] | None:
        if self.dual_tracker is None:
            return None
        if self._in_eval_mode:
            raise RuntimeError("Call opt.train() before dual_state_dict() so primal weights are active.")
        pid_by_id = self._current_pid_by_param_id()
        return self.dual_tracker.state_dict(pid_by_id=pid_by_id, cpu_offload=True)

    def load_dual_state_dict(self, sd: dict[str, Any] | None):
        if self.dual_tracker is not None and sd is not None:
            self._resync_tracked_params()
            pid_by_id = self._current_pid_by_param_id()
            self.dual_tracker.load_state_dict(sd, pid_by_id=pid_by_id)

    def _current_pid_by_param_id(self) -> dict[int, int]:
        pid_by_id: dict[int, int] = {}
        idx = 0
        for g in self.param_groups:
            for p in g["params"]:
                pid_by_id[id(p)] = idx
                idx += 1
        return pid_by_id

    @_disable_dynamo
    @torch.no_grad()
    def step(
        self,
        closure: Callable[[], torch.Tensor] | None = None,
        *,
        lr_ratio: float | None = None,
        ratio_override: float | None = None,
        gamma_override: float | None = None,
        loss: float | None = None,
    ):
        del loss
        if self._in_eval_mode:
            if closure is None:
                raise RuntimeError("AdaPolar.step() called while EMA weights are swapped in. Call opt.train() first.")
            self.train()

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self.last_step_skipped = False
        active_grad_params: list[torch.Tensor] = []
        newly_trainable: list[torch.Tensor] = []
        seen_active: set[int] = set()
        for grp in self.param_groups:
            for p in grp["params"]:
                if (p.requires_grad or p.grad is not None) and id(p) not in self._tracked_param_ids:
                    newly_trainable.append(p)
                if p.grad is not None:
                    if p.grad.is_sparse:
                        raise RuntimeError("AdaPolar does not support sparse gradients; use sparse=False.")
                    if id(p) not in seen_active:
                        seen_active.add(id(p))
                        active_grad_params.append(p)
        if not active_grad_params:
            return loss
        eff_ratio_arg = lr_ratio if lr_ratio is not None else ratio_override
        if eff_ratio_arg is not None and (not math.isfinite(float(eff_ratio_arg)) or float(eff_ratio_arg) < 0):
            raise ValueError("lr_ratio must be finite and nonnegative")
        if gamma_override is not None and not math.isfinite(float(gamma_override)):
            raise ValueError("gamma_override must be finite")
        for g in self.param_groups:
            for key in ("lr", "base_lr", "max_lr", "initial_lr", "weight_decay", "bias_lr_mult"):
                value = float(g.get(key, 0.0))
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid {key}: {value}")
            if eff_ratio_arg is not None and not math.isfinite(
                max(float(g.get(key, 0.)) for key in ("lr","base_lr","max_lr","initial_lr")) * float(eff_ratio_arg)
            ):
                raise ValueError("Nonfinite effective learning rate")

        # A preceding GradScaler or whole-model norm check may already have
        # validated the reduced gradients. Otherwise skip a bad step atomically.
        # Like sharded broadcast, this requires the same reduced grads on all ranks.
        devices = {p.device.type for p in active_grad_params}
        with ExitStack() as stack:
            for device_type in devices:
                if torch.amp.autocast_mode.is_autocast_available(device_type):
                    stack.enter_context(torch.autocast(device_type=device_type, enabled=False))
            if not self.gradients_prechecked:
                groups = defaultdict(list)
                for p in active_grad_params:
                    if p.grad.numel():
                        groups[(p.device, p.dtype)].append(p.grad.detach())
                for grads in groups.values():
                    norms = torch._foreach_norm(grads, float("inf"))
                    if not bool(torch.isfinite(torch.stack(norms)).all()):
                        self.last_step_skipped = True
                        return loss
            if newly_trainable:
                self._resync_tracked_params()
                self._rebuild_topology()
                self._compiled_plan_key = None
            sharding_now, wsz, my_rank = self._dist_info()
            if sharding_now:
                self._ensure_shard_plan(wsz)
            self._ensure_execution_plan(active_grad_params, sharding_now, wsz, my_rank)
            self.global_step += 1
            return self._apply_finite_step(loss, eff_ratio_arg, gamma_override, sharding_now, my_rank)

    def _apply_finite_step(self, loss, eff_ratio_arg, gamma_override, sharding_now, my_rank):
        applied_lrs: list[float] = []
        group_gammas: list[float] = []
        for group in self.param_groups:
            cand_b = max(
                float(group.get("base_lr", 0.0)),
                float(group.get("max_lr", 0.0)),
                float(group.get("initial_lr", 0.0)),
            )
            base_lr_g = cand_b if cand_b > 0.0 else float(group["lr"])
            group["base_lr"] = base_lr_g
            if eff_ratio_arg is not None:
                r_g = float(eff_ratio_arg)
                step_lr = base_lr_g * r_g
                group["lr"] = step_lr
            else:
                step_lr = float(group["lr"])
                if step_lr > base_lr_g:
                    base_lr_g = step_lr
                    group["base_lr"] = step_lr
                r_g = step_lr / max(1e-12, base_lr_g) if base_lr_g > 0.0 else 1.0
            g_env = float(gamma_override) if gamma_override is not None else max(0.0, min(1.0, r_g))
            applied_lrs.append(step_lr)
            group_gammas.append(g_env)

        delta_sum_acc: list[torch.Tensor] = []
        pre_qr_map = self._coalesced_model_wide_qr_prepass()

        for bank in self._mat_banks:
            grp = self.param_groups[bank.group_idx]
            self._step_fast_matrix_bank(
                bank,
                grp,
                step_lr=applied_lrs[bank.group_idx],
                gamma_env=group_gammas[bank.group_idx],
                delta_sum_acc=delta_sum_acc,
                pre_rho_and_ref=pre_qr_map.get(id(bank)),
            )

        for g_idx, p, st, topo, allow_wd_fb in self._fallback_items:
            grp = self.param_groups[g_idx]
            wd_fb = float(grp["weight_decay"]) if allow_wd_fb else 0.0
            sdtype = st["exp_avg"].dtype
            grad_raw = p.grad.detach()
            grad_s = grad_raw if grad_raw.dtype == sdtype else grad_raw.to(dtype=sdtype)
            self._step_matrix_param_fallback(
                p,
                grad_s,
                st,
                topo,
                grp,
                wd_p=wd_fb,
                step_lr=applied_lrs[g_idx],
                gamma_env=group_gammas[g_idx],
                delta_sum_acc=delta_sum_acc,
            )

        for vbank in self._vec_banks:
            grp = self.param_groups[vbank.group_idx]
            self._step_fast_vector_bank(vbank, grp, step_lr_vec=applied_lrs[vbank.group_idx])

        if sharding_now:
            for r, dt_lists in self._rank_bcast_lists.items():
                global_src = (
                    torch.distributed.get_global_rank(self.process_group, r)
                    if self.process_group is not None
                    else r
                )
                for dt, dv, tot_numel, t_list in dt_lists:
                    direct = (
                        self.broadcast_bucket_bytes is not None and len(t_list) == 1
                        and t_list[0].is_contiguous()
                    )
                    if direct:
                        coalesced = t_list[0].view(-1)
                    elif my_rank == r:
                        coalesced = torch._utils._flatten_dense_tensors(t_list)
                    else:
                        coalesced = torch.empty((tot_numel,), device=dv, dtype=dt)
                    if self.process_group is not None:
                        torch.distributed.broadcast(coalesced, src=global_src, group=self.process_group)
                    else:
                        torch.distributed.broadcast(coalesced, src=global_src)
                    if my_rank != r and not direct:
                        torch._foreach_copy_(t_list, torch._utils._unflatten_dense_tensors(coalesced, t_list))
                    del coalesced

        primary_gamma = group_gammas[0] if group_gammas else 1.0
        if self.dual_tracker is not None:
            # When sharded across DDP ranks, track post-broadcast `p.data` identically on all ranks (`state_lookup=None`)
            self.dual_tracker.update(state_lookup=(None if sharding_now else self.state), gamma_env=primary_gamma)

        if self.report_delta and delta_sum_acc:
            d0 = delta_sum_acc[0].device
            all_d = delta_sum_acc if all(t.device == d0 for t in delta_sum_acc) else [t.to(device=d0) for t in delta_sum_acc]
            mean_d_t = torch.cat(all_d).mean()
            mean_delta = float(mean_d_t.item())
        else:
            mean_delta = float(self.param_groups[0]["delta_polar"])

        self.last_step_info = {
            "step": self.global_step,
            "lr": applied_lrs[0] if applied_lrs else 0.0,
            "gamma": primary_gamma,
            "delta_eff": mean_delta,
            "mean_delta_eff": mean_delta,
            "dual_w": float(self.dual_tracker.last_w) if self.dual_tracker is not None else 0.0,
            "step_norm": 0.0,
        }
        if not self.report_delta:
            self.last_step_info.pop("mean_delta_eff")
            self.last_step_info.pop("delta_eff")
        return loss

    @_disable_dynamo
    def eval(self):
        if self.dual_tracker is None or self._in_eval_mode or self.dual_tracker.updates == 0:
            return
        self.dual_tracker.swap_in(state_lookup=self.state)
        self._in_eval_mode = True

    @_disable_dynamo
    def train(self):
        if self.dual_tracker is not None and self._in_eval_mode:
            self.dual_tracker.swap_out(state_lookup=self.state)
            self._in_eval_mode = False

    @contextmanager
    def eval_mode(self):
        was_eval = self._in_eval_mode
        try:
            if not was_eval:
                self.eval()
            yield
        finally:
            if not was_eval and self._in_eval_mode:
                self.train()

    average_parameters = eval_mode

    @_disable_dynamo
    def state_dict(
        self,
        *,
        include_dual: bool = True,
        cpu_offload: bool = False,
        allow_partial_shard: bool = False,
    ) -> dict:
        if self._in_eval_mode:
            raise RuntimeError("Call opt.train() before state_dict() so primal weights are active.")
        sharded_now, wsz, my_rank = self._dist_info()
        if sharded_now:
            self._ensure_shard_plan(wsz)
            if (not allow_partial_shard) and self.global_step > 0:
                warnings.warn(
                    "AdaPolar.state_dict() called while `ddp_shard=True` is active: each rank holds only its owned shard. "
                    "Save per-rank checkpoints (`allow_partial_shard=True`) or call `opt.consolidate_state_dict()` to gather all shards.",
                    UserWarning,
                    stacklevel=2,
                )
        raw_sd = super().state_dict()
        curr_params = [p for g in self.param_groups for p in g["params"]]
        saved_pids = [pid for g in raw_sd["param_groups"] for pid in g["params"]]
        param_by_pid = dict(zip(saved_pids, curr_params, strict=True))
        pid_by_id = {id(p): pid for pid, p in zip(saved_pids, curr_params, strict=True)}

        clean_state: dict[Any, dict[str, Any]] = {}
        for pid, st_d in raw_sd["state"].items():
            p_ref = param_by_pid.get(pid)
            if sharded_now and p_ref is not None and self._shard_owner.get(id(p_ref)) != my_rank:
                continue
            clean_st: dict[str, Any] = {}
            for k, v in st_d.items():
                if torch.is_tensor(v):
                    vt = v.detach()
                    if k == "exp_avg" and p_ref is not None and vt.numel() == p_ref.numel():
                        vt = vt.reshape(p_ref.shape)
                    clean_st[k] = (
                        vt.to(device="cpu", memory_format=torch.contiguous_format, copy=True)
                        if cpu_offload
                        else vt.clone(memory_format=torch.contiguous_format)
                    )
                else:
                    clean_st[k] = v
            clean_state[pid] = clean_st
        sd = {
            "state": clean_state,
            "param_groups": raw_sd["param_groups"],
            "adapolar_meta": {
                "global_step": self.global_step,
                "is_partial_shard": bool(sharded_now and self.global_step > 0),
                "shard_rank": (my_rank if sharded_now else 0),
                "shard_world_size": (wsz if sharded_now else 1),
                "owners": ({pid: self._shard_owner[id(p)] for pid,p in param_by_pid.items()
                            if id(p) in self._shard_owner} if sharded_now else None),
                "layout": [(self._param_meta.get(id(p), ("",))[0], tuple(p.shape)) for p in curr_params],
                "dual_tracker": (
                    None
                    if (not include_dual or self.dual_tracker is None)
                    else self.dual_tracker.state_dict(pid_by_id=pid_by_id, cpu_offload=cpu_offload)
                ),
            },
        }
        return sd

    @_disable_dynamo
    def consolidate_state_dict(
        self,
        to_rank: int | None = 0,
        *,
        include_dual: bool = True,
        cpu_offload: bool = True,
    ) -> dict | None:
        """Gather a complete unsharded `state_dict` across all DDP ranks onto `to_rank` (or all ranks if `to_rank=None`)."""
        sharded_now, wsz, my_rank = self._dist_info()
        if not sharded_now:
            return self.state_dict(include_dual=include_dual, cpu_offload=cpu_offload, allow_partial_shard=True)
        self._ensure_shard_plan(wsz)
        local_sd = self.state_dict(include_dual=False, cpu_offload=True, allow_partial_shard=True)
        gathered: list[dict | None] = [None] * wsz
        if self.process_group is not None:
            torch.distributed.all_gather_object(gathered, local_sd["state"], group=self.process_group)
        else:
            torch.distributed.all_gather_object(gathered, local_sd["state"])
        if to_rank is not None and my_rank != int(to_rank):
            return None
        curr_params = [p for g in self.param_groups for p in g["params"]]
        saved_pids = [pid for g in local_sd["param_groups"] for pid in g["params"]]
        owner_by_pid = {pid: self._shard_owner.get(id(p)) for pid, p in zip(saved_pids, curr_params, strict=True)}
        merged_state: dict[Any, dict[str, Any]] = {}
        for r_idx, rank_state in enumerate(gathered):
            if rank_state is not None:
                for pid, st_d in rank_state.items():
                    if st_d and owner_by_pid.get(pid, r_idx) == r_idx:
                        merged_state[pid] = st_d
        pid_by_id = self._current_pid_by_param_id()
        return {
            "state": merged_state,
            "param_groups": local_sd["param_groups"],
            "adapolar_meta": {
                "global_step": self.global_step,
                "is_partial_shard": False,
                "layout": local_sd["adapolar_meta"]["layout"],
                "shard_rank": None,
                "shard_world_size": wsz,
                "dual_tracker": (
                    None
                    if (not include_dual or self.dual_tracker is None)
                    else self.dual_tracker.state_dict(pid_by_id=pid_by_id, cpu_offload=cpu_offload)
                ),
            },
        }

    @_disable_dynamo
    def load_state_dict(self, state_dict: dict):
        if self._in_eval_mode:
            raise RuntimeError("Call opt.train() before load_state_dict().")
        meta = state_dict.get("adapolar_meta")
        sharded_now, wsz, my_rank = self._dist_info()
        if meta is not None and bool(meta.get("is_partial_shard", False)):
            saved_wsz = int(meta.get("shard_world_size", 1))
            saved_rk = int(meta.get("shard_rank", -1))
            if (not sharded_now) or wsz != saved_wsz or my_rank != saved_rk:
                raise RuntimeError(
                    f"Cannot load partial sharded AdaPolar state_dict from (rank={saved_rk}, world_size={saved_wsz}) "
                    f"into (sharded={sharded_now}, rank={my_rank}, world_size={wsz}). "
                    f"Load matching per-rank shards or save an unsharded checkpoint via `opt.consolidate_state_dict()`."
                )

        raw_saved_state = state_dict.get("state", {})
        saved_groups = state_dict.get("param_groups", [])
        saved_pids = [pid for g in saved_groups for pid in g["params"]]

        current = [p for g in self.param_groups for p in g["params"]]
        layout = (meta or {}).get("layout")
        if layout is not None:
            if len(current) != len(layout):
                raise ValueError("AdaPolar checkpoint parameter count mismatch")
            for p, (saved_name, saved_shape) in zip(current, layout):
                name = self._param_meta.get(id(p), ("",))[0]
                if tuple(p.shape) != tuple(saved_shape) or (saved_name and name and name != saved_name):
                    raise ValueError(f"Bad checkpoint parameter order or shape: {name}, {saved_name}")
        owners = (meta or {}).get("owners") if (meta or {}).get("is_partial_shard") else None
        if owners is not None:
            if any(pid not in saved_pids or not 0 <= r < wsz for pid,r in owners.items()):
                raise ValueError("Invalid shard ownership map")
            if any(owners.get(pid) != my_rank for pid in raw_saved_state):
                raise ValueError("Rank state and ownership map disagree")
        if self._mat_banks:
            self._unbind_active_banks()
        self._vec_banks.clear()
        self._fallback_items.clear()
        self._rank_bcast_lists.clear()
        self._compiled_plan_key = None

        # Restore param_groups with empty state first to avoid allocating duplicate `p.dtype` GPU copies
        super().load_state_dict({"state": {}, "param_groups": saved_groups})
        for grp in self.param_groups:
            for dk, dv in self.defaults.items():
                grp.setdefault(dk, dv)
            grp.setdefault("base_lr", float(grp.get("max_lr", grp.get("initial_lr", grp["lr"]))))
            _validate_group_hyperparams(grp)
        self._shard_owner.clear()
        self._shard_plan_sig = None
        self._topo_grp_sig = self._layout_signature()
        self._compiled_plan_key = None
        self._rebuild_topology()
        self._all_params.clear()
        self._tracked_param_ids.clear()
        self._resync_tracked_params()
        if sharded_now:
            if owners is not None:
                self._shard_owner = {id(p):owners[pid] for pid,p in zip(saved_pids, current, strict=True) if pid in owners}
                self._shard_plan_sig = (wsz, ())
            self._ensure_shard_plan(wsz)
            if (meta or {}).get("is_partial_shard") and any(
                pid in raw_saved_state and self._shard_owner.get(id(p)) != my_rank
                for pid,p in zip(saved_pids, current, strict=True)
            ):
                raise ValueError("Legacy shard ownership changed. Recover the original owners before resuming.")

        curr_params = [p for g in self.param_groups for p in g["params"]]
        pid_by_id: dict[int, Any] = {}
        for pid, p in zip(saved_pids, curr_params, strict=True):
            pid_by_id[id(p)] = pid
            if sharded_now and self._shard_owner.get(id(p)) != my_rank:
                continue
            if pid in raw_saved_state and raw_saved_state[pid]:
                sdtype = _state_dtype(p)
                st = self.state[p]
                for k, orig_v in raw_saved_state[pid].items():
                    if k == "master_param" and p.dtype not in (torch.float16, torch.bfloat16):
                        continue
                    if torch.is_tensor(orig_v):
                        vt = orig_v.detach()
                        if k == "exp_avg" and vt.numel() == p.numel():
                            vt = vt.reshape(p.shape)
                        if k.startswith("_row_cov"):
                            rc_dt = torch.float64 if sdtype == torch.float64 else torch.float32
                            st[k] = vt.to(device=p.device, dtype=rc_dt, memory_format=torch.contiguous_format, copy=True)
                        elif vt.is_floating_point():
                            st[k] = vt.to(device=p.device, dtype=sdtype, memory_format=torch.contiguous_format, copy=True)
                        else:
                            st[k] = vt.to(device=p.device, memory_format=torch.contiguous_format, copy=True)
                    else:
                        st[k] = orig_v

        self.last_step_info = {}
        self.last_step_skipped = False
        if meta is not None:
            self.global_step = int(meta["global_step"])
            if meta.get("dual_tracker") is not None and self.dual_tracker is not None:
                self.dual_tracker.load_state_dict(meta["dual_tracker"], pid_by_id=pid_by_id)
        if self.dual_tracker is not None:
            self.dual_tracker._cached_plan_key = None


def _run_selftest():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[AdaPolar Standalone SelfTest] device={device} (zero external dependencies!)", flush=True)

    # 1. Single-hit sparse row Theorem-11 Cauchy bound + second-moment energy conservation
    b = 0.95
    t_ref, j0 = 11, 4
    exact_coord_bound = (
        (1.0 - b) * (b ** (t_ref + 1 - j0)) / (1.0 - b ** (t_ref + 1))
    ) / math.sqrt((1.0 - b) * (b ** (t_ref - j0)) / (1.0 - b**t_ref))

    for dim_k in (64, 128):
        vocab, lr, wd = 192, 3.0e-3, 0.10
        torch.manual_seed(713)
        emb = nn.Embedding(vocab, dim_k).to(device)
        nn.init.normal_(emb.weight, std=0.02)
        opt = AdaPolar(emb, lr=lr, betas=(0.95, 0.95), weight_decay=wd, ddp_shard=False, track_dual=False)
        for st in range(1, 13):
            g = torch.zeros((vocab, dim_k), device=device, dtype=torch.float32)
            if st <= 3:
                for r in range(8):
                    g[r, 0] = 4.0 * (1.0 + 0.1 * r)
                    g[r, 1] = 2.0 * ((-1.0) ** r)
            else:
                for r in range(8):
                    s_sgn = 1.0 if (r % 2 == 0) else -1.0
                    g[r, 0] = 6.0 + 1.5 * s_sgn
                    g[r, 1] = 6.0 - 1.5 * s_sgn
                    g[r, 2] = 0.5 * ((r + st) % 3 - 1)
            if st == j0:
                g[42, 0], g[42, 1] = 10.0, 1.0e-5
                g[43, 0], g[43, 1] = 1.0e4, 1.0e4
            emb.weight.grad = g
            wb = emb.weight.detach().clone()
            v_before = float(opt._mat_banks[0].v_rot[0, 42].float().sum().item()) if (st == 11 and opt._mat_banks) else 0.0
            opt.step()
            disp = (wb * (1.0 - lr * wd) - emb.weight.detach()) / lr
            if st == 11:
                r42 = float(disp[42].pow(2).mean().sqrt().item())
                r43 = float(disp[43].pow(2).mean().sqrt().item())
                v_after = float(opt._mat_banks[0].v_rot[0, 42].float().sum().item())
                v_ratio = (v_after / b) / max(1e-30, v_before)
                three_dim_bound = math.sqrt(3.0 / float(dim_k)) * exact_coord_bound
                assert abs(r42 - three_dim_bound) < 5e-5, f"Row42 mismatch: {r42} vs {three_dim_bound}"
                assert r43 <= three_dim_bound * 1.001, f"Row43 mismatch: {r43}"
                assert abs(v_ratio - 1.0) < 1e-5, f"Energy conservation mismatch: {v_ratio}"
                print(f"  [PASS k={dim_k:3d}] Row42 RMS={r42:.6f} == {three_dim_bound:.6f} | v_energy_ratio={v_ratio:.8f}", flush=True)
            opt.zero_grad(set_to_none=True)

    # 2. Standard PyTorch CosineAnnealingLR + Checkpoint save/load exact next-step parity (`0.0` diff!)
    class _MiniNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(96, 64)
            self.dw = nn.Conv1d(64, 64, kernel_size=5, padding=2, groups=64)
            self.q = nn.Linear(64, 64, bias=False)
            self.up = nn.Linear(64, 128, bias=False)
            self.down = nn.Linear(128, 64, bias=True)
            self.norm = nn.LayerNorm(64)
            self.head = nn.Linear(64, 96, bias=False)

        def forward(self, tok):
            x = self.emb(tok).transpose(1, 2)
            x = (x + self.dw(x)).transpose(1, 2)
            x = self.norm(x + self.q(x) + self.down(torch.nn.functional.silu(self.up(x))))
            return self.head(x)

    torch.manual_seed(99)
    net_a = _MiniNet().to(device)
    net_b = _MiniNet().to(device)
    net_b.load_state_dict(net_a.state_dict())

    opt_a = AdaPolar(net_a, lr=3e-3, weight_decay=0.1, bias_lr_mult=0.2, ddp_shard=False)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=20, eta_min=3e-4)

    for st in range(1, 16):
        tok = torch.randint(0, 96, (4, 16), device=device)
        tgt = torch.randint(0, 96, (4, 16), device=device)
        opt_a.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(net_a(tok).reshape(-1, 96), tgt.reshape(-1))
        loss.backward()
        opt_a.step()
        sched_a.step()
        if st == 11:
            import io

            buf = io.BytesIO()
            torch.save({"w": net_a.state_dict(), "o": opt_a.state_dict(), "s": sched_a.state_dict()}, buf)
            ckpt_bytes = buf.getvalue()
        if st == 12:
            import io

            ckpt = torch.load(io.BytesIO(ckpt_bytes), weights_only=False)
            net_b.load_state_dict(ckpt["w"])
            opt_b = AdaPolar(net_b, lr=3e-3, weight_decay=0.1, bias_lr_mult=0.2, ddp_shard=False)
            sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=20, eta_min=3e-4)
            opt_b.load_state_dict(ckpt["o"])
            sched_b.load_state_dict(ckpt["s"])
        if st >= 12:
            opt_b.zero_grad(set_to_none=True)
            loss_b = torch.nn.functional.cross_entropy(net_b(tok).reshape(-1, 96), tgt.reshape(-1))
            loss_b.backward()
            opt_b.step()
            sched_b.step()

    max_p_diff = max(float((pa - pb).abs().max().item()) for pa, pb in zip(net_a.parameters(), net_b.parameters()))
    with opt_a.average_parameters(), opt_b.average_parameters():
        max_ema_diff = max(float((pa - pb).abs().max().item()) for pa, pb in zip(net_a.parameters(), net_b.parameters()))
    assert max_p_diff == 0.0 and max_ema_diff == 0.0, f"Checkpoint parity diff: primal={max_p_diff} ema={max_ema_diff}"
    print(f"  [PASS] CosineAnnealingLR + Checkpoint Resume Exact Parity (primal_diff={max_p_diff}, ema_diff={max_ema_diff})", flush=True)

    # 3. Small-vocab (`vocab < d_model`) & non-uniform fallback blocks (`io_max_basis_block=48` -> `[37, 37, 36]`)
    for tag, v_sz, d_sz, io_blk in (("small_vocab", 32, 128, 2048), ("nonuniform_fb", 64, 110, 48)):
        torch.manual_seed(1713)
        emb_s = nn.Embedding(v_sz, d_sz).to(device)
        nn.init.normal_(emb_s.weight, std=0.02)
        opt_s = AdaPolar(
            emb_s, lr=3e-3, betas=(0.95, 0.95), weight_decay=0.0, io_max_basis_block=io_blk, ddp_shard=False, track_dual=False
        )
        # Step 0 eval_mode no-op check
        w0_snap = emb_s.weight.detach().clone()
        with opt_s.eval_mode():
            assert torch.equal(emb_s.weight, w0_snap)
        for st in range(1, 12):
            g_s = torch.zeros((v_sz, d_sz), device=device, dtype=torch.float32)
            for r in range(6):
                g_s[r, 0] = 3.0 + 0.2 * st
                g_s[r, 1] = (-1.0) ** r * 2.0
                g_s[r, 2] = 0.7 * ((r + st) % 3 - 1)
            if st == j0:
                g_s[19, 0], g_s[19, 1] = 25.0, 1e-6
            emb_s.weight.grad = g_s
            wb_s = emb_s.weight.detach().clone()
            opt_s.step()
            if st == 11:
                disp_s = (wb_s - emb_s.weight.detach()) / 3e-3
                assert float(disp_s[25].abs().max().item()) == 0.0, f"{tag}: unhit row 25 leaked update!"
                r19 = float(disp_s[19].pow(2).mean().sqrt().item())
                bound_s = math.sqrt(3.0 / float(d_sz)) * exact_coord_bound
                assert r19 <= bound_s * 1.002, f"{tag}: single-hit row 19 exceeded bound ({r19} > {bound_s})"
            opt_s.zero_grad(set_to_none=True)
        print(f"  [PASS {tag}] unhit_leak=0.0 | single_hit_rms={r19:.6f} <= {bound_s:.6f}", flush=True)

    # 4. `torch.float64` + `channels_last` grouped Conv2d/ConvTranspose2d + multi-group `base_lr` + progressive unfreeze
    class _EdgeNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_g = nn.Conv2d(16, 16, kernel_size=3, padding=1, groups=4, bias=False)
            self.deconv_g = nn.ConvTranspose2d(16, 16, kernel_size=3, padding=1, groups=4, bias=True)
            self.proj = nn.Linear(16, 16, bias=False)
            self.frozen = nn.Linear(16, 16, bias=False)
            self.frozen.weight.requires_grad_(False)

        def forward(self, x):
            y = torch.nn.functional.gelu(self.conv_g(x))
            y = self.deconv_g(y).mean(dim=(-2, -1))
            return self.proj(y) + self.frozen(y)

    edge_f64 = _EdgeNet().to(device=device, dtype=torch.float64)
    frozen_init_snap = edge_f64.frozen.weight.detach().clone()
    opt_f64 = AdaPolar(edge_f64, lr=2e-3, mode="finetune", weight_decay=0.0, ddp_shard=False)
    for st in range(1, 12):
        if st == 3:
            opt_f64.param_groups[0]["weight_decay"] = 0.05
            edge_f64.frozen.weight.requires_grad_(True)
        opt_f64.zero_grad(set_to_none=True)
        x64 = torch.randn(2, 16, 6, 6, device=device, dtype=torch.float64)
        (edge_f64(x64).square().mean() * 1e20).backward()
        opt_f64.step()
    assert not torch.equal(edge_f64.frozen.weight, frozen_init_snap), "Progressive unfreeze on AdaPolar(model) did not update!"
    assert all(torch.isfinite(p).all() for p in edge_f64.parameters()), "float64 1e20 refresh step overflowed!"
    sd_f64 = opt_f64.state_dict(cpu_offload=True)
    opt_f64.load_state_dict(sd_f64)

    edge_cl = _EdgeNet().to(device=device).to(memory_format=torch.channels_last)
    edge_cl.frozen.weight.requires_grad_(True)
    opt_cl = AdaPolar(
        [
            {"params": [edge_cl.conv_g.weight, edge_cl.deconv_g.weight, edge_cl.deconv_g.bias], "lr": 1e-3},
            {"params": [edge_cl.proj.weight, edge_cl.frozen.weight], "lr": 5e-3},
        ],
        model=edge_cl,
        lr=3e-3,
        ddp_shard=False,
    )
    assert opt_cl.param_groups[0]["base_lr"] == 1e-3 and opt_cl.param_groups[1]["base_lr"] == 5e-3
    opt_cl.zero_grad(set_to_none=True)
    x_cl = torch.randn(2, 16, 6, 6, device=device).to(memory_format=torch.channels_last)
    (edge_cl(x_cl).square().mean()).backward()
    opt_cl.step(lr_ratio=0.5)
    assert abs(opt_cl.param_groups[0]["lr"] - 5e-4) < 1e-12 and abs(opt_cl.param_groups[1]["lr"] - 2.5e-3) < 1e-12
    # Inject Inf/NaN gradients across matrix, grouped conv fallback, and 1D bias -> must be exact atomic whole-step skip!
    snap_cl = [p.detach().clone() for p in edge_cl.parameters()]
    prev_gs = opt_cl.global_step
    prev_ema_u = opt_cl.dual_tracker.updates
    for idx_p, p_cl in enumerate(edge_cl.parameters()):
        p_cl.grad = torch.full_like(p_cl, float("inf") if idx_p % 2 == 0 else float("nan"))
    opt_cl.step(lr_ratio=0.5)
    assert opt_cl.last_step_skipped and opt_cl.global_step == prev_gs and opt_cl.dual_tracker.updates == prev_ema_u
    for s_old, p_now in zip(snap_cl, edge_cl.parameters()):
        assert torch.equal(s_old, p_now), "Non-finite Inf/NaN gradient mutated weights!"
    with opt_cl.eval_mode():
        assert all(torch.isfinite(p).all() for p in edge_cl.parameters()), "Non-finite gradient poisoned PowerDualEMA!"

    # Also test finetune + decay_vectors=True + weight_decay > 0 (vector anchor branch) & live layout mutation guard
    vec_ft = nn.LayerNorm(16).to(device=device)
    opt_vft = AdaPolar([{"params": list(vec_ft.parameters()), "decay_vectors": True}], lr=1e-3, mode="finetune", weight_decay=0.05, ddp_shard=False)
    for p_v in vec_ft.parameters():
        p_v.grad = torch.randn_like(p_v)
    opt_vft.step()
    assert not opt_vft.last_step_skipped and all(torch.isfinite(p_v).all() for p_v in vec_ft.parameters())
    raised_layout = False
    try:
        opt_cl.param_groups[0]["max_basis_block"] = 8
        for p_cl in edge_cl.parameters():
            p_cl.grad = torch.zeros_like(p_cl)
        opt_cl.step()
    except ValueError:
        raised_layout = True
    assert raised_layout, "Expected ValueError on live max_basis_block layout mutation after global_step > 0!"
    print("  [PASS] float64(1e20 refresh) + channels_last + multi-group base_lr + progressive unfreeze + atomic Inf/NaN skip + finetune vector anchor", flush=True)

    # 5. BF16-rotation Schur-carry orthogonal-cancellation stress test + rank-1 sCholQR2 + q>1 sparse `_row_cov`
    qo_bf = torch.eye(64, device=device, dtype=torch.float32).unsqueeze(0)
    max_bf16_ratio = 0.0
    for ti in range(100):
        th = 0.12 + 0.013 * ti
        cs, sn = math.cos(th), math.sin(th)
        qn_bf = torch.eye(64, device=device, dtype=torch.float32).unsqueeze(0)
        qn_bf[0, 0, 0], qn_bf[0, 1, 0] = cs, sn
        qn_bf[0, 0, 1], qn_bf[0, 1, 1] = sn, -cs
        sc_bf = 10.0 ** ((ti % 20) * 0.2 - 2.0)
        mf_bf = torch.zeros((1, 1, 64), device=device, dtype=torch.float32)
        mf_bf[0, 0, 0], mf_bf[0, 0, 1] = cs * sc_bf, sn * sc_bf
        vf_bf = (mf_bf.bfloat16() @ qo_bf.bfloat16()).float().square()
        vn_bf = _schur_carry_transport_blocks(mf_bf, vf_bf, qo_bf, qn_bf, 1.0, ieee_fp32=False, rot_dtype=torch.bfloat16)
        alp = 0.95 / (1.0 - 0.95 ** (12 + (ti % 9)))
        ib2 = 1.0 / (1.0 - 0.95 ** (11 + (ti % 9)))
        b2p = 0.95 ** (1 + (ti % 9))
        mr_bf = ((mf_bf * alp).bfloat16() @ qn_bf.bfloat16()).float()
        bnd = alp / math.sqrt(b2p * ib2)
        rat = float((mr_bf / ((vn_bf * b2p * ib2).sqrt() + 1e-8)).abs().max().item()) / bnd
        max_bf16_ratio = max(max_bf16_ratio, rat)
    assert max_bf16_ratio <= 1.02, f"BF16 Schur-carry cancellation breached bound: {max_bf16_ratio:.2f}x"

    # Rank-1 b=128 sCholQR2 orthogonality + underflow/overflow scale invariance
    v_r1 = torch.randn(1, 128, 1, device=device)
    g_r1 = torch.cat([v_r1 @ v_r1.transpose(1, 2) * 1e-35, v_r1 @ v_r1.transpose(1, 2) * 1e36], dim=0)
    ax_i128 = torch.eye(128, device=device).unsqueeze(0).expand(2, 128, 128).clone()
    q_r1 = _qr_axes_only(g_r1, ax_i128, allow_gpu_scholqr2=True)
    orth_r1 = float((torch.bmm(q_r1.double().transpose(1, 2), q_r1.double()) - ax_i128.double()).abs().max().item())
    assert orth_r1 < 1e-5, f"Rank-1 extreme-scale sCholQR2 orthogonality drift: {orth_r1}"

    # q = b1^2 / b2 > 1 (`betas=(0.98, 0.90)`) step=1500 sparse `_row_cov` cold-init no `0 * inf = NaN`
    emb_q = nn.Embedding(16, 32).to(device)
    opt_q = AdaPolar(emb_q, lr=1e-3, betas=(0.98, 0.90), ddp_shard=False, track_dual=False)
    g_q = torch.zeros_like(emb_q.weight)
    g_q[0] = 1.0
    emb_q.weight.grad = g_q
    opt_q.step()
    sd_q = opt_q.state_dict()
    for st_q in sd_q["state"].values():
        st_q["step"] = 1500
        st_q.pop("_row_cov", None)
    opt_q.load_state_dict(sd_q)
    emb_q.weight.grad = g_q.clone()
    opt_q.step()
    assert torch.isfinite(emb_q.weight).all() and torch.isfinite(opt_q._mat_banks[0]._row_cov).all()
    print(
        f"  [PASS] BF16 Schur-carry guard (max_ratio={max_bf16_ratio:.6f}) + rank-1 sCholQR2 (orth={orth_r1:.2e}) + q>1 sparse cov",
        flush=True,
    )

    # 6. Rank-deficient large-scale (`loss.sum()`) rotated moment combination + non-refresh realizability guard
    max_rd_rms_ratio = 0.0
    for f_ref in (1, 10):
        for nest_flag in (True, False):
            lin_rd = nn.Linear(64, 128, bias=False).to(device)
            conv_rd = nn.Conv2d(32, 32, kernel_size=3, padding=1, groups=2, bias=False).to(device)
            emb_rd = nn.Embedding(40, 48).to(device)
            mod_rd = nn.ModuleList([lin_rd, conv_rd, emb_rd])
            opt_rd = AdaPolar(
                mod_rd,
                lr=1.0,
                weight_decay=0.0,
                basis_refresh=f_ref,
                nesterov_2d=nest_flag,
                max_basis_block=32,
                io_max_basis_block=32,
                ddp_shard=False,
                track_dual=False,
            )
            g_u = torch.Generator(device=device)
            g_u.manual_seed(2026 + f_ref * 10 + int(nest_flag))
            for st_rd in range(1, 16):
                u_l = torch.randn(128, 1, generator=g_u, device=device)
                v_l = torch.randn(1, 64, generator=g_u, device=device)
                lin_rd.weight.grad = (u_l @ v_l) * 2.5e4
                u_c = torch.randn(32, 1, generator=g_u, device=device)
                v_c = torch.randn(1, 144, generator=g_u, device=device)
                conv_rd.weight.grad = ((u_c @ v_c) * 2.5e4).reshape_as(conv_rd.weight)
                g_e = torch.zeros_like(emb_rd.weight)
                hit_r = (st_rd * 7) % 30
                g_e[hit_r] = torch.randn(48, generator=g_u, device=device) * 2.5e4
                emb_rd.weight.grad = g_e
                w_prev_l = lin_rd.weight.detach().clone()
                w_prev_c = conv_rd.weight.detach().clone()
                w_prev_e = emb_rd.weight.detach().clone()
                opt_rd.step()
                chi_t = (1.0 - 0.95**st_rd) * (
                    (
                        ((0.95**4) / 0.95) * _closed_form_dense_cov(st_rd - 1, 0.95, 0.95)
                        + ((1.0 - 0.95**2) ** 2) / 0.05
                    )
                    / ((1.0 - 0.95 ** (st_rd + 1)) ** 2)
                    if nest_flag
                    else (
                        ((0.95**2) / 0.95) * _closed_form_dense_cov(st_rd - 1, 0.95, 0.95)
                        + ((1.0 - 0.95) ** 2) / 0.05
                    )
                    / ((1.0 - 0.95**st_rd) ** 2)
                )
                bnd_rms = math.sqrt(chi_t)
                for w_p, w_n in ((w_prev_l, lin_rd.weight), (w_prev_c, conv_rd.weight)):
                    rms_u = float((w_p - w_n.detach()).float().pow(2).mean().sqrt().item())
                    max_rd_rms_ratio = max(max_rd_rms_ratio, rms_u / bnd_rms)
                assert float((w_prev_e[39] - emb_rd.weight.detach()[39]).abs().max().item()) == 0.0
    assert max_rd_rms_ratio <= 1.05, f"Rank-deficient large-scale update breached bound: {max_rd_rms_ratio:.3f}x"
    print(
        f"  [PASS] Rank-deficient large-scale (`loss.sum()`) rotated moment stability (max_rms_ratio={max_rd_rms_ratio:.4f})",
        flush=True,
    )

    print("[AdaPolar Standalone SelfTest] ALL TESTS PASSED.", flush=True)


if __name__ == "__main__":
    _run_selftest()
