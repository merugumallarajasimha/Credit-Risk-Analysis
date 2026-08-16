import numpy as np
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from model import CreditRiskANN
from preprocessing import preprocess

DATA_DIR = "data"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


def train():
    from preprocessing import load_data
    df = load_data()
    input_dim = preprocess(df)

    X_train = torch.tensor(np.load(os.path.join(DATA_DIR, "X_train.npy")), dtype=torch.float32)
    y_train = torch.tensor(np.load(os.path.join(DATA_DIR, "y_train.npy")), dtype=torch.float32).unsqueeze(1)
    X_val = torch.tensor(np.load(os.path.join(DATA_DIR, "X_val.npy")), dtype=torch.float32)
    y_val = torch.tensor(np.load(os.path.join(DATA_DIR, "y_val.npy")), dtype=torch.float32).unsqueeze(1)

    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)

    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CreditRiskANN(input_dim).to(device)

    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5, min_lr=1e-6)

    best_val_loss = float("inf")
    patience_counter = 0
    epochs = 100

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)

        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                preds = model(xb)
                loss = criterion(preds, yb)
                val_loss += loss.item() * xb.size(0)

        val_loss /= len(val_loader.dataset)
        scheduler.step(val_loss)

        print(f"Epoch {epoch+1:03d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, "best_model.pt"))
        else:
            patience_counter += 1
            if patience_counter >= 10:
                print("Early stopping triggered.")
                break

    torch.save(model.state_dict(), os.path.join(MODEL_DIR, "final_model.pt"))
    print("Training complete. Model saved to models/final_model.pt")


if __name__ == "__main__":
    train()
