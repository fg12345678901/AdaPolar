"""Train a small classifier on concentric rings with PyTorch and AdaPolar."""

import torch
from torch import nn

from adapolar import AdaPolar


def rings(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    labels = torch.randint(2, (n,))
    angle = 2 * torch.pi * torch.rand(n)
    radius = 0.5 + labels + 0.12 * torch.randn(n)
    points = torch.stack((angle.cos(), angle.sin()), dim=1)
    return points * radius[:, None], labels


def main() -> None:
    torch.manual_seed(42)
    torch.set_num_threads(1)
    x_val, y_val = rings(1024)
    model = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 2))
    optimizer = AdaPolar(model, lr=3e-3)
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        print(f"Initial validation loss: {criterion(model(x_val), y_val):.4f}")

    for step in range(1, 101):
        x, y = rings(128)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()

        if step % 25 == 0:
            model.eval()
            with optimizer.average_parameters(), torch.no_grad():
                logits = model(x_val)
                val_loss = criterion(logits, y_val)
                accuracy = (logits.argmax(1) == y_val).float().mean()
                print(f"Step {step:3d} | EMA loss {val_loss:.4f} | accuracy {accuracy:.1%}")
            model.train()


if __name__ == "__main__":
    main()
