"""Export averaged weights and resume training on CPU, using temporary files."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

from adapolar import AdaPolar


def build_model() -> nn.Module:
    return nn.Sequential(nn.Embedding(32, 16), nn.Linear(16, 32))


def build_training_state():
    model = build_model()
    optimizer = AdaPolar(model, lr=3e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)
    return model, optimizer, scheduler


def train_step(model, optimizer, scheduler, tokens):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(tokens)
    targets = (tokens + 1) % 32
    loss = nn.functional.cross_entropy(logits, targets)
    loss.backward()
    optimizer.step()
    if not optimizer.last_step_skipped:
        scheduler.step()


def run(directory: Path) -> None:
    torch.manual_seed(42)
    torch.set_num_threads(1)
    model, optimizer, scheduler = build_training_state()
    tokens = torch.arange(32)
    for _ in range(10):
        train_step(model, optimizer, scheduler, tokens)

    # For inference, save the model while the averaged weights are active.
    model.eval()
    with optimizer.average_parameters(), torch.no_grad():
        predictions = model(tokens)
        torch.save(model.state_dict(), directory / "inference.pt")

    # For training, save the live weights and the optimizer, which includes the EMA.
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        },
        directory / "training.pt",
    )

    inference_model = build_model()
    inference_model.load_state_dict(torch.load(directory / "inference.pt", weights_only=True))
    inference_model.eval()
    with torch.no_grad():
        torch.testing.assert_close(inference_model(tokens), predictions)
    print("Verified exported inference weights.")

    model, optimizer, scheduler = build_training_state()
    checkpoint = torch.load(directory / "training.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])

    model.eval()
    with optimizer.average_parameters(), torch.no_grad():
        torch.testing.assert_close(model(tokens), predictions)
    print(f"Restored EMA predictions at step {optimizer.global_step}.")

    train_step(model, optimizer, scheduler, tokens)
    print(f"Resumed training at step {optimizer.global_step}.")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        run(Path(tmp))
