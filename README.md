<h1 align="center">AdaPolar</h1>

<p align="center"><strong>Noise-Aware Polar Optimization for Deep Learning</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.44591"><img src="https://img.shields.io/badge/arXiv-2612.44591-b31b1b.svg" alt="arXiv:2612.44591"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.44591">Paper</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="examples/train_lm.py">Train an LM</a> ·
  <a href="docs/training.md">Tuning guide</a> ·
  <a href="#results">Results</a>
</p>

AdaPolar is a PyTorch optimizer that amplifies weak, consistent signals while damping
noise. Copy [`adapolar.py`](adapolar.py) next to your script and use **one base learning rate**
from token embeddings to the output head.

```python
from adapolar import AdaPolar
optimizer = AdaPolar(model, lr=3e-3)
```

On [LLaMA-1.2B](#results), AdaPolar matched AdamW's final validation loss in **20.2 hours
vs. 29.9 hours**, using **35% fewer tokens**.

[![Purple and orange start with the same momentum. Whitening separates the two. The weaker green direction persists across batches and gets a larger update than orange.](assets/overview.png)](assets/overview.png)

**Why does the weaker signal get the larger update?** Purple and orange have the same
raw momentum (1.00), but orange varies much more across minibatches. Green starts at
just 0.20 and stays consistent. AdaPolar first equalizes gradient scales, then damps
unreliable directions. In this example, green ends up at **0.99** and orange at **0.48**.

## Quick start

Use Python 3.10+ and PyTorch 2.6+. You can [copy the single file](adapolar.py)
or install from source and try a causal Transformer on CPU.

```bash
git clone https://github.com/fg12345678901/AdaPolar.git
cd AdaPolar
python -m pip install .
python examples/train_lm.py
```

The [Transformer](examples/train_lm.py) learns to continue a repeating four-token
pattern. It prints the parameter roles and compares live and averaged weights on
held-out sequences. For a smaller first test, run [`python examples/quickstart.py`](examples/quickstart.py).
Both generate their own data.

## Use it in your training loop

Move your model to its training device, then pass the **model itself** to AdaPolar.
That lets it identify embedding tables and output heads.

```diff
- optimizer = torch.optim.AdamW(model.parameters(), lr=adamw_lr)
+ optimizer = AdaPolar(model, lr=3e-3)
```

Keep your forward pass and loss. If you use a per-update scheduler, build it on the
new optimizer and advance it after successful updates.

```python
optimizer.zero_grad(set_to_none=True)
loss = loss_fn(model(inputs), targets)
loss.backward()
optimizer.step()
if not optimizer.last_step_skipped:
    scheduler.step()
```

AdaPolar tracks an exponential moving average (EMA) by default. Use it for validation
and inference. Exiting the context restores your live weights.

```python
import torch

model.eval()
with optimizer.average_parameters(), torch.no_grad():
    predictions = model(validation_inputs)
model.train()
```

**Export** the model inside the context. **Resume training** from a checkpoint saved
outside it, including the optimizer and scheduler states.
[See both in a working example](examples/checkpoint.py).

## Choose a learning rate

**One base LR per run.** For language model pretraining, start with `3e-3` or use
the closest tested setting below. On LLaMA-1.2B, the default reached **2.44634**
EMA loss, just **0.00037** above the reported run at `2.25e-3`.

| Training setup | Peak&nbsp;rate | Weight decay |
| --- | ---: | ---: |
| [Pretraining defaults](docs/training.md#choosing-a-learning-rate) | `3e-3` | `0.10` |
| [LLaMA-160M / 360M](docs/training.md#pretraining) | `4.5e-3` | `0.10` |
| [LLaMA-1.2B](docs/training.md#pretraining) | `2.25e-3` | `0.10` |
| [Image restoration](docs/training.md#other-workloads) | `3e-3` | `0.05` |
| [Nanopore basecalling](docs/training.md#other-workloads) | `3e-3` | `0.02` |
| [RoBERTa / Qwen LoRA](docs/training.md#lora) | `1e-3` | `0.001` |

**Changing batch size?** See [48 runs across eight batch and noise settings](docs/training.md#batch-size-and-noise)
to decide when to try a second rate. The [training guide](docs/training.md) also covers
[full fine-tuning](docs/training.md#full-fine-tuning), [gradient accumulation](docs/training.md#training-loop),
and [distributed checkpoints](docs/training.md#distributed-training).

## Results

We trained LLaMA-1.2B on FineWeb-Edu with four H100s under shared iterate averaging
(`PowerDualEMA`). At AdamW's final validation cross-entropy of **2.5295**, AdaPolar used
**35% fewer tokens** and **32% less training time**.

[![AdaPolar reaches validation cross-entropy 2.5295 at about 16.4B tokens. AdamW reaches it at 25.2B.](assets/llama-1.2b.svg)](assets/llama-1.2b.svg)

The plot shows checkpoints every 500 updates from 2.1B tokens onward.
We estimate when AdaPolar reaches 2.5295 by linear interpolation between checkpoints.

| Optimizer | Tokens to 2.5295 | Time to 2.5295 | Full 25.2B run | Final EMA (live) |
| --- | ---: | ---: | ---: | ---: |
| AdamW | 25.2B | 29.9 h | 29.9 h | 2.5295 (2.5362) |
| AdaPolar | **16.4B** | **20.2 h** | 31.0 h | **2.4460** (**2.4562**) |

At the full token budget, AdaPolar took 3.7% longer and led under both shared EMA
(**2.4460** vs. 2.5295) and unaveraged live weights (**2.4562** vs. 2.5362).
See the [training settings and memory measurements](docs/training.md#pretraining).

## Reference implementation

[`adapolar.py`](adapolar.py) (`v1.0.1` on `main`) adds a non-refresh realizability floor
for rank-deficient or unnormalized gradients while matching the frozen paper tag
`v1.0.0-paper` (`SHA256: 25f5962f...` in Appendix B of [*AdaPolar: Noise-Aware Polar
Optimization for Deep Learning*](https://arxiv.org/abs/2612.44591)) to `< 1e-12` in FP64 on full-rank gradients. The
five-step polynomial **Monotone-Q5** is named `monotone_s8` in the source.

<details>
<summary>Compatibility, self-tests and source checksum</summary>

Run `python adapolar.py` and `python -m unittest discover -s tests` to check checkpoint
recovery, EMA, rotated moment stability, and handling of nonfinite gradients. The checks
and examples passed on CPU with PyTorch 2.6, 2.7, 2.8, and 2.9. PyTorch 2.9 may warn
about the older TF32 API.

Verify the file from the repository root.

```bash
python -c "import hashlib, pathlib; print(hashlib.sha256(pathlib.Path('adapolar.py').read_bytes()).hexdigest())"
```

Expected SHA-256 (`v1.0.1`, `main` — adds rotated-space 2D moment combination and non-refresh realizability floor for rank-deficient / unnormalized `loss.sum()` gradients; matches `v1.0.0-paper` to `< 1e-12` in FP64 on full-rank gradients)

```text
0247272f8bb87ceb30db984b8d93b246299d82c6d7204b6721ca4ea448a55568
```

Frozen paper snapshot (`git checkout v1.0.0-paper`)

```text
25f5962ff89257237466875ab95a0e355a9d1b80a952a900402dd33c4bfe4ff8
```

</details>

## Citation

```bibtex
@article{gao2026adapolar,
  title   = {AdaPolar: Noise-Aware Polar Optimization for Deep Learning},
  author  = {Gao, Mingyu and Liu, Yijun and Cai, Changhong and Jiang, Youxin and Wang, Yilin and Zhu, Qingfu and Che, Wanxiang},
  journal = {arXiv preprint arXiv:2612.44591},
  url     = {https://arxiv.org/abs/2612.44591},
  year    = {2026}
}
```

## License

Released under the [MIT License](LICENSE).
