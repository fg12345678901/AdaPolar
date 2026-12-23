"""Train a tiny causal Transformer to continue a repeating four-token pattern."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from adapolar import AdaPolar


def lr_factor(completed: int, warmup: int, total: int) -> float:
    """LambdaLR sets the learning rate for the next update, starting at update 1."""
    if not 0 <= warmup < total:
        raise ValueError("Expected 0 <= warmup < total")
    step = min(completed + 1, total)
    if step <= warmup:
        return step / warmup
    progress = (step - warmup) / (total - warmup)
    return 0.1 + 0.45 * (1 + math.cos(math.pi * progress))


def train_update(model, optimizer, scheduler, microbatches):
    """Accumulate equal numbers of target tokens, then clip and update once."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for tokens in microbatches:
        loss = next_token_loss(model, tokens)
        (loss / len(microbatches)).backward()

    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    if not optimizer.last_step_skipped:
        scheduler.step()


def next_token_loss(model, tokens):
    logits = model(tokens[:, :-1])
    targets = tokens[:, 1:]
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten())


@torch.no_grad()
def evaluate(model, optimizer, tokens):
    was_training = model.training
    model.eval()
    raw = next_token_loss(model, tokens)
    with optimizer.average_parameters():
        ema = next_token_loss(model, tokens)
    model.train(was_training)
    print(f"Step {optimizer.global_step:3d} | raw loss {raw:.4f} | EMA loss {ema:.4f}")


class TinyLM(nn.Module):
    def __init__(self, vocab_size=32, length=16, width=32):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, width)
        self.position = nn.Embedding(length, width)
        self.block = nn.TransformerEncoderLayer(
            width,
            nhead=4,
            dim_feedforward=2 * width,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.norm = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, vocab_size, bias=False)
        self.register_buffer("mask", torch.ones(length, length, dtype=torch.bool).triu(1))

    def forward(self, tokens):
        length = tokens.size(1)
        positions = torch.arange(length, device=tokens.device)
        x = self.embed(tokens) + self.position(positions)
        x = self.block(x, src_mask=self.mask[:length, :length])
        return self.lm_head(self.norm(x))


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    model = TinyLM()
    optimizer = AdaPolar(model, lr=3e-3, weight_decay=0.10)
    total = 240
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda done: lr_factor(done, warmup=10, total=total)
    )
    for role, group in optimizer.audit_roles().items():
        print(f"{role}: {group['count']} tensors")

    def sample(batch_size):
        # Each row has its own random pattern. Predict 16 targets from 17 tokens.
        pattern = torch.randint(model.embed.num_embeddings, (batch_size, 4))
        return pattern.repeat(1, 5)[:, :17]

    validation = sample(128)
    evaluate(model, optimizer, validation)
    for step in range(1, total + 1):
        train_update(model, optimizer, scheduler, [sample(16), sample(16)])
        if step % 40 == 0:
            evaluate(model, optimizer, validation)


if __name__ == "__main__":
    main()
