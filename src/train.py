import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from model import Conv1DDenoisingAutoencoder

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/demo_synthetic_gw_segments.npz")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    args = parser.parse_args()

    data = np.load(args.data)
    X_train, Y_train = data["X_train"], data["Y_train"]
    X_val, Y_val = data["X_val"], data["Y_val"]

    model = Conv1DDenoisingAutoencoder()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    loader = DataLoader(
        TensorDataset(torch.tensor(X_train[:, None, :]), torch.tensor(Y_train[:, None, :])),
        batch_size=args.batch, shuffle=True
    )
    vx, vy = torch.tensor(X_val[:, None, :]), torch.tensor(Y_val[:, None, :])
    history = []

    for epoch in range(1, args.epochs + 1):
        losses = []
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            losses.append(loss.detach().item())

        with torch.no_grad():
            val_loss = loss_fn(model(vx), vy).item()

        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val_loss}
        history.append(row)
        print(row)

    Path("outputs/models").mkdir(parents=True, exist_ok=True)
    Path("outputs/metrics").mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), "outputs/models/conv1d_denoising_autoencoder.pt")
    pd.DataFrame(history).to_csv("outputs/metrics/training_history.csv", index=False)

if __name__ == "__main__":
    main()
