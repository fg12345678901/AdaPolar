<h1 align="center">AdaPolar</h1>

<p align="center">
  <strong>Noise-Aware Polar Optimization for Deep Learning</strong>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="adapolar.py">Source</a> ·
  <a href="examples">Examples</a> ·
  <a href="#training-and-evaluation">Usage</a> ·
  <a href="#pretraining-results">Results</a>
</p>

AdaPolar is a single-file PyTorch optimizer with **one base learning rate** for the whole model.
It equalizes gradient scales before deciding which directions to amplify.

On [LLaMA-1.2B](#pretraining-results), it matched AdamW's final loss with **36% fewer tokens** and **34% less wall time**.

```python
from adapolar import AdaPolar
optimizer = AdaPolar(model, lr=3e-3)
```

[![A weak, steady direction starts at 0.20 and reaches 0.99 after whitening and damped polar filtering. A noisy direction starts at 1.00 and ends at 0.48.](assets/overview.png)](assets/overview.png)

**Why normalize first?** In this example, purple and orange have the same raw momentum
(1.00), but orange varies much more across minibatches. Green is weak (0.20) and steady.
After whitening and damped polar filtering, green gets roughly twice the update of
orange (0.99 vs. 0.48).

## Quick start

Use Python 3.10+ and PyTorch 2.6+. If you already have PyTorch, copy
[`adapolar.py`](adapolar.py) next to your training script. It needs only PyTorch and the
Python standard library.

To install from source and try the [CPU example](examples/quickstart.py), use these commands.

```bash
git clone https://github.com/fg12345678901/AdaPolar.git
cd AdaPolar
python -m pip install .
python examples/quickstart.py
```

The example generates two concentric rings and trains a small classifier for 100 steps.
On CPU with PyTorch 2.8, validation loss fell from **0.6941** to **0.4419** using averaged
weights for the final evaluation. No dataset download is needed.

## Training and evaluation

Move your model to its training device first. Pass the **model itself** to AdaPolar so it
can identify embeddings, output heads, convolution groups, and other parameter roles.

```python
import torch
from adapolar import AdaPolar

optimizer = AdaPolar(model, lr=3e-3)
model.train()
for inputs, targets in train_loader:
    optimizer.zero_grad(set_to_none=True)
    loss = loss_fn(model(inputs), targets)
    loss.backward()
    optimizer.step()
```

AdaPolar tracks an exponential moving average (EMA) of the weights by default.
Use the averaged weights for validation and inference. Leaving the context restores
the training weights.

```python
model.eval()
with optimizer.average_parameters(), torch.no_grad():
    logits = model(validation_inputs)
model.train()
```

### Saving and resuming

| Goal | When to save | What to save |
| --- | --- | --- |
| Export for inference | Inside `optimizer.average_parameters()` | `model.state_dict()` |
| Resume training | After leaving the context | Model, optimizer (includes EMA), and scheduler states |

Run `python examples/checkpoint.py` to [verify both paths](examples/checkpoint.py).
It checks the exported predictions, reloads a single-process checkpoint, and takes the next training step.

### Practical settings

- **Pretraining.** The defaults are `lr=3e-3` and `weight_decay=0.10`. Tune the base learning rate for your training budget.
- **Fine-tuning.** Set `mode="finetune"`. The default weight decay becomes `0.01` and pulls regularized weights toward their initial values.
- **Parameter groups.** Use `AdaPolar(groups, model=model)` to retain module information. Inspect `optimizer.audit_roles()` when using custom layers or LoRA. Embeddings require dense gradients (`sparse=False`).
- **LR schedules.** Call `scheduler.step()` after `optimizer.step()` only when `optimizer.last_step_skipped` is false. This keeps the schedule aligned if AdaPolar rejects nonfinite gradients.
- **Distributed checkpoints.** With optimizer state sharded across DDP ranks, call `optimizer.consolidate_state_dict(to_rank=0)` on every rank and save the result on rank 0.

## Pretraining results

On **LLaMA-1.2B** trained on FineWeb-Edu with four H100s, AdaPolar matched AdamW's
final validation cross-entropy of 2.5331 in **36% fewer tokens** and **34% less wall time**.

| Optimizer | Tokens to 2.5331 | Time to 2.5331 | Full run (25.2B tokens) | Final validation loss |
| --- | ---: | ---: | ---: | ---: |
| AdamW | 25.2B | 30.0 h | 30.0 h | 2.5331 |
| AdaPolar | **16.2B** | **19.9 h** | 31.0 h | **2.4460** |

The paper reports AdaPolar with averaged weights. Its unaveraged final loss was **2.4562**.
This run used a base learning rate of `2.25e-3` for AdaPolar and `7.5e-4` for AdamW, both
with cosine decay.

## Reference implementation

[`adapolar.py`](adapolar.py) matches the standalone implementation identified in Appendix B
of *AdaPolar: Noise-Aware Polar Optimization for Deep Learning*. The paper calls the
five-step polynomial **Monotone-Q5**. Its original code identifier is `monotone_s8`.

Run `python adapolar.py` for the built-in checks, including checkpoint recovery,
EMA, and handling of nonfinite gradients. The checks and both examples passed on CPU
with PyTorch 2.6, 2.7, 2.8, and 2.9. PyTorch 2.9 may warn about the older TF32 API.

<details>
<summary>Verify the source file</summary>

```bash
python -c "import hashlib, pathlib; print(hashlib.sha256(pathlib.Path('adapolar.py').read_bytes()).hexdigest())"
```

Expected SHA-256

```text
25f5962ff89257237466875ab95a0e355a9d1b80a952a900402dd33c4bfe4ff8
```

</details>
