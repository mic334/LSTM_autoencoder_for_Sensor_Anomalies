import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from src.model import LSTMAutoencoder
from pathlib import Path

CHECKPOINT_PATH = Path("data/model_checkpoint.pt")

def train(
    model: LSTMAutoencoder,
    train_loader: DataLoader,
    epochs: int = 30,
    lr: float = 1e-3,
    device: str = "cpu",
) -> list[float]:

    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            reconstruction = model(batch)
            loss = criterion(reconstruction, batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        history.append(avg_loss)

        if epoch % 5 == 0:
            print(f"Epoch [{epoch:3d}/{epochs}] | Loss: {avg_loss:.6f}")

    # Salvataggio checkpoint
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CHECKPOINT_PATH)
    print(f"Model saved to {CHECKPOINT_PATH}")

    return history