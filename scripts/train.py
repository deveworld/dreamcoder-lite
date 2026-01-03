#!/usr/bin/env python3
"""DreamCoder Light - Training Script

Train the neural program synthesizer.
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

sys.path.insert(0, str(Path(__file__).parent.parent))

from neural.model import Seq2SeqSynthesizer
from neural.dataset import SynthesisDataset, collate_fn
from neural.vocab import PAD_IDX


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    teacher_forcing_ratio: float = 0.5,
) -> float:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0

    for batch in dataloader:
        examples = batch["examples"].to(device)
        code = batch["code"].to(device)

        optimizer.zero_grad()

        # Forward pass (teacher forcing)
        logits = model(examples, code, teacher_forcing_ratio)

        # Loss: compare logits[:, t] with target[:, t+1] (next token prediction)
        # logits: (batch, seq_len-1, vocab)
        # target: (batch, seq_len)
        target = code[:, 1:]  # shift left (remove SOS)
        logits = logits[:, : target.size(1), :]  # align lengths

        loss = criterion(logits.reshape(-1, logits.size(-1)), target.reshape(-1))

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Evaluate on validation set."""
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for batch in dataloader:
            examples = batch["examples"].to(device)
            code = batch["code"].to(device)

            logits = model(examples, code, teacher_forcing_ratio=1.0)
            target = code[:, 1:]
            logits = logits[:, : target.size(1), :]

            loss = criterion(logits.reshape(-1, logits.size(-1)), target.reshape(-1))
            total_loss += loss.item()

    return total_loss / len(dataloader)


def main():
    parser = argparse.ArgumentParser(description="Train neural synthesizer")
    parser.add_argument(
        "--data", type=str, default="data/train.json", help="Training data"
    )
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--hidden", type=int, default=256, help="Hidden size")
    parser.add_argument("--layers", type=int, default=2, help="Number of layers")
    parser.add_argument(
        "--save", type=str, default="models/synthesizer.pt", help="Save path"
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load dataset
    print(f"Loading data from {args.data}...")
    dataset = SynthesisDataset(args.data)

    # Split train/val
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        collate_fn=collate_fn,
    )

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    # Model
    model = Seq2SeqSynthesizer(hidden_size=args.hidden, num_layers=args.layers)
    model.to(device)

    # Training setup
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3)

    # Training loop
    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        # Decrease teacher forcing over time
        tf_ratio = max(0.5, 1.0 - epoch * 0.02)

        train_loss = train_epoch(
            model, train_loader, optimizer, criterion, device, tf_ratio
        )
        val_loss = evaluate(model, val_loader, criterion, device)

        scheduler.step(val_loss)

        print(
            f"Epoch {epoch:3d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | TF: {tf_ratio:.2f}"
        )

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            Path(args.save).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), args.save)
            print("  -> Saved best model")

    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")
    print(f"Model saved to {args.save}")


if __name__ == "__main__":
    main()
