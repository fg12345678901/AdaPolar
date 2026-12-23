# Training with AdaPolar

[Pretraining](#pretraining) · [LoRA](#lora) · [Full fine-tuning](#full-fine-tuning) · [EMA](#ema-and-checkpoints) · [DDP](#distributed-training)

## Replacing AdamW or Muon

Start from the model weights. Move the model to its training device and set
`requires_grad` before creating the optimizer. If you have a Muon loop with a second
optimizer for embeddings, the output head, and biases, replace both with one AdaPolar.

```python
from adapolar import AdaPolar

optimizer = AdaPolar(model, lr=3e-3)
for role, group in optimizer.audit_roles().items():
    print(role, group["count"], group["names"][:3])
```

- Give AdaPolar the module so it can identify embeddings and output heads. A tied
  embedding and output head share one parameter, listed once under `embed`.
- Use dense gradients for embeddings (`sparse=False`). Rows absent from the batch
  can still have zero gradient.
- To keep custom parameter groups, use `AdaPolar(groups, model=model)`. Build fresh
  groups and a fresh scheduler so old per-group learning rates and optimizer state
  stay out of the new run.

## Choosing a learning rate

**My AdamW run uses `3e-4`. What should I try?** For pretraining, start with the
closest AdaPolar run below, or try the default `3e-3`. On LLaMA-1.2B we used
`7.5e-4` for AdamW and `2.25e-3` for AdaPolar. That pair alone cannot tell us how
to convert an AdamW learning rate on another task. For adapters, use the
[LoRA settings](#lora).

If you have budget for three short pretraining runs, compare `1.5e-3`, `3e-3`,
and `4.5e-3`. Keep initialization, token order, global batch size, update count, and
schedule fixed. Compare EMA validation loss on the same held-out tokens. Record the
live loss alongside it. Confirm close results over a longer run before picking a winner.

### What the sweeps showed

On LLaMA-1.2B, two learning rates stayed close from a short trial through the
full 25.2B-token budget. Their final EMA validation losses differed by just
**0.00037**. We used `2.25e-3` for the [reported run](../README.md#results).

| 1.2B peak LR | 800 updates | 24,000 updates |
| --- | ---: | ---: |
| `2.25e-3` | 3.07047 | 2.44597 |
| `3e-3` | 3.07056 | 2.44634 |
| `4.2e-3` | 3.07270 | — |

Each column reports final EMA validation cross-entropy on FineWeb-Edu.
The short runs used 80 warmup updates. The full runs used 480.

<details>
<summary>360M sweep with 1,500 updates and 100 warmup updates</summary>

| 360M peak LR | EMA validation loss |
| --- | ---: |
| `1.5e-3` | 3.06696 |
| `3e-3` | 3.03428 |
| `4.5e-3` | 3.02802 |
| `6e-3` | 3.03080 |

</details>

## Pretraining

All three LLaMA runs used sequence length 2,048, **1,048,576 tokens per update**,
gradient norm clipping at 1.0, and weight decay 0.10. We used linear warmup followed
by cosine decay to 10% of the peak LR. Warmup counts optimizer updates.

| Model | Peak LR | Warmup | Total updates | Live loss | EMA loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| 160M | `4.5e-3` | 150 | 3,200 | 3.0587 | 3.0476 |
| 360M | `4.5e-3` | 200 | 7,000 | 2.7797 | 2.7667 |
| 1.2B | `2.25e-3` | 480 | 24,000 | 2.4562 | 2.4460 |

**How much memory and time should I budget?** The full 1.2B runs below used four
H100s, BF16 mixed precision and the same token budget. Peak allocated memory is
the maximum across ranks. AdamW kept its optimizer state on every rank. Muon and
AdaPolar sharded optimizer state. Batch size and sharding both affect these costs.

| Optimizer | Peak per GPU | Tokens/s across 4 GPUs | Training time |
| --- | ---: | ---: | ---: |
| AdamW | 63.3 GiB | 233.4k | 30.0 h |
| Muon + AdamW | 55.8 GiB | 231.5k | 30.2 h |
| AdaPolar | 62.7 GiB | 225.6k | 31.0 h |

## Training loop

Keep your warmup and decay schedule if it already works for your workload.
Construct AdaPolar with the **peak** LR, then attach the scheduler. The
[runnable Transformer](../examples/train_lm.py) shows a `LambdaLR` that reaches
the peak on the last warmup update and 10% of the peak on the final update.

For a Hugging Face causal LM that returns `.loss`, pass a list of microbatches
with `input_ids` and `labels` on the model's device. This example assumes equal
numbers of scored tokens per microbatch.

```python
import torch

def train_update(model, optimizer, scheduler, microbatches):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for batch in microbatches:
        loss = model(**batch).loss
        (loss / len(microbatches)).backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    if not optimizer.last_step_skipped:
        scheduler.step()
```

We checked this loop on small, randomly initialized Llama models with tied and
untied embeddings and on a Qwen2 model with PEFT adapters (Transformers 4.57.1,
PEFT 0.17.1, PyTorch 2.9 CPU). The [standalone example](../examples/train_lm.py)
uses only PyTorch.

- For variable amounts of padding, weight each mean loss by its share of the
  scored tokens in the update. Clip once after accumulation.
- With a PyTorch scheduler, call `optimizer.step()`. If you already compute a
  multiplier in your loop, use `optimizer.step(lr_ratio=ratio)` instead and omit
  the scheduler. A ratio of `0.1` applies 10% of the base LR.
- When using a gradient scaler, unscale before clipping. The scaler can skip the
  optimizer call entirely. Advance your per-update scheduler only if
  `optimizer.global_step` increased.

## LoRA

Attach the adapters and freeze the backbone first. The paper used one LR for both
factors. This is the standalone starting point for the standard initialization runs.

```python
optimizer = AdaPolar(model, lr=1e-3, weight_decay=1e-3, mode="pretrain")
```

**Why `pretrain` for LoRA?** The mode chooses the weight decay rule. The adapter
experiments used ordinary decoupled decay toward zero, which the code calls
`pretrain`. The adapter factors remain trainable while the backbone stays frozen.

| Model and task | Rank | Batch | Warmup | Updates |
| --- | ---: | ---: | ---: | ---: |
| RoBERTa-base on QNLI | 16 | 32 | 23 | 384 |
| Qwen2.5-0.5B on GSM8K | 32 | 16 | 24 | 400 |

Both used adapter scaling `alpha / rank = 1`, dropout 0.05, and linear warmup
followed by cosine decay to `1e-4`. RoBERTa also trained its classifier.
The Qwen run adapted the attention and MLP projections in the last 12 layers,
accumulating two microbatches of eight examples.

Inspect `optimizer.audit_roles()` after inserting adapters. Matrix shapes and module
types affect routing, so the two factors can appear under different roles even
when they share a learning rate.

<details>
<summary>Matching the adapter experiments more closely</summary>

The adapter runs capped both `max_basis_block` and `io_max_basis_block` at 1024.
For comparison across optimizers, they used one shared external power EMA with
`track_dual=False`. The standalone example uses the built-in EMA. The two trackers
initialize their first average differently. If you already maintain external
averaged weights, disable the internal tracker and use your own evaluation context.

</details>

## Full fine-tuning

Set `mode="finetune"` to pull regularized parameters toward their starting weights.
Load the pretrained weights first. Default weight decay becomes `0.01`. The mode
leaves the default LR at `3e-3`, so pass your intended peak LR explicitly.

```python
optimizer = AdaPolar(model, mode="finetune", lr=peak_lr)
```

For a first full-model trial, use a conservative rate from an existing fine-tuning
run and check validation loss early. The adapter table above covers frozen backbones.

## EMA and checkpoints

AdaPolar updates its EMA after each successful step. On LLaMA-1.2B, averaging
improved validation loss from 2.4562 to 2.4460. In the short CPU example, the
average lags behind the rapidly improving live model. Track both on the same
validation batch when choosing which weights to export.

`model.eval()` controls layers such as dropout. `optimizer.average_parameters()`
temporarily swaps in the averaged weights. Use both to evaluate the EMA.

```python
model.eval()
with optimizer.average_parameters(), torch.no_grad():
    torch.save(model.state_dict(), "inference.pt")

# The training weights are active again here.
torch.save({
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "scheduler": scheduler.state_dict(),
}, "training.pt")
model.train()
```

Save the inference file **inside** the context. A `state_dict()` kept in memory
can still refer to live tensors when the context exits. The single-process training
checkpoint already contains the EMA in the optimizer state. For exact continuation
of stochastic training, also restore your data position, RNG states, and any gradient
scaler. [Run the checkpoint example](../examples/checkpoint.py).

## Distributed training

With an initialized multi-rank process group, AdaPolar shards optimizer state by
default. DDP still synchronizes gradients. All ranks need the same parameter order,
active parameters, and reduced gradients at each update. If accumulating with
`no_sync()`, synchronize on the last microbatch.

For a single optimizer checkpoint, all ranks call the collective **outside** the EMA
context. With the default process group, rank 0 writes the result.

```python
state = optimizer.consolidate_state_dict(to_rank=0)
if torch.distributed.get_rank() == 0:
    torch.save(state, "optimizer.pt")
```

Save the corresponding live model and scheduler too. A regular
`optimizer.state_dict()` on rank 0 contains only its local shard.
