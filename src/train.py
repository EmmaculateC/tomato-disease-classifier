"""CLI training pipeline for the Tomato Leaf Disease Classifier.

Supports training and benchmarking multiple convolutional architectures
('cnn', 'vgg', 'resnet50') on CUDA GPUs using automatic mixed precision (AMP),
ReduceLROnPlateau learning-rate scheduling, and validation-loss EarlyStopping.
Protects previously saved checkpoints from being overwritten by weaker models.
"""

import argparse
import copy
import json
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from src.config import (
    ASSETS_DIR,
    CLASS_INDICES_PATH,
    EPOCHS,
    MODEL_PATH,
    MODELS_DIR,
    SEED,
)
from src.models import get_model
from src.preprocess import create_dataloaders, prepare_tomato_dataset


def set_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible training runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_training_curves(history: dict[str, list[float]], arch: str) -> None:
    """Plot and save side-by-side training/validation accuracy and loss curves.

    Args:
        history: Dictionary containing per-epoch 'accuracy', 'val_accuracy',
            'loss', and 'val_loss' lists.
        arch: Architecture name used to prefix the output PNG filename.
    """
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history["accuracy"], label="Train")
    axes[0].plot(history["val_accuracy"], label="Validation")
    axes[0].set_title(f"{arch.upper()} — Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(history["loss"], label="Train")
    axes[1].plot(history["val_loss"], label="Validation")
    axes[1].set_title(f"{arch.upper()} — Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.tight_layout()
    output_path = ASSETS_DIR / f"{arch}_training_curves.png"
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved training curves to {output_path}")


def train(arch: str = "cnn", epochs: int = EPOCHS) -> None:
    """Train a specified model architecture and persist the best checkpoint.

    Args:
        arch: Model architecture identifier ('cnn', 'vgg', or 'resnet50').
        epochs: Maximum number of training epochs before early stopping.
    """
    set_seed(SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Training on device: {device}"
        + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
    )

    dataset_dir = prepare_tomato_dataset()
    train_loader, val_loader, class_names = create_dataloaders(dataset_dir)

    # Persist numeric class index -> directory label mapping for inference
    idx_to_class = {str(i): name for i, name in enumerate(class_names)}
    with open(CLASS_INDICES_PATH, "w", encoding="utf-8") as f:
        json.dump(idx_to_class, f, indent=2)
    print(f"Saved {len(class_names)} class indices to {CLASS_INDICES_PATH}")

    model = get_model(arch, num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())
    patience, patience_counter = 3, 0
    history: dict[str, list[float]] = {
        "accuracy": [],
        "val_accuracy": [],
        "loss": [],
        "val_loss": [],
    }

    for epoch in range(1, epochs + 1):
        # --- Training Phase (Mixed Precision) ---
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * images.size(0)
            train_correct += (outputs.argmax(dim=1) == labels).sum().item()
            train_total += labels.size(0)

        # --- Validation Phase ---
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                val_correct += (outputs.argmax(dim=1) == labels).sum().item()
                val_total += labels.size(0)

        epoch_train_loss = train_loss / train_total
        epoch_train_acc = train_correct / train_total
        epoch_val_loss = val_loss / val_total
        epoch_val_acc = val_correct / val_total

        history["loss"].append(epoch_train_loss)
        history["accuracy"].append(epoch_train_acc)
        history["val_loss"].append(epoch_val_loss)
        history["val_accuracy"].append(epoch_val_acc)

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Train Loss: {epoch_train_loss:.4f}, Acc: {epoch_train_acc:.4f} | "
            f"Val Loss: {epoch_val_loss:.4f}, Acc: {epoch_val_acc:.4f}"
        )

        scheduler.step(epoch_val_loss)

        # Track best weights and enforce early stopping on validation loss plateau
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_val_acc = epoch_val_acc
            best_weights = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    model.load_state_dict(best_weights)

    # Guard against overwriting a stronger previously saved model checkpoint
    save_model = True
    if MODEL_PATH.exists():
        prev_ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        prev_loss = prev_ckpt.get("best_val_loss", float("inf"))
        if best_val_loss >= prev_loss:
            save_model = False
            print(
                f"\n[{arch.upper()}] Val Loss ({best_val_loss:.4f}) did not beat existing "
                f"saved model ({prev_loss:.4f}). Keeping existing model at {MODEL_PATH}."
            )

    if save_model:
        torch.save(
            {
                "arch": arch,
                "num_classes": len(class_names),
                "best_val_loss": best_val_loss,
                "best_val_acc": best_val_acc,
                "state_dict": model.state_dict(),
            },
            MODEL_PATH,
        )
        print(f"\nSaved best {arch.upper()} model to {MODEL_PATH}")

    save_training_curves(history, arch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Tomato Leaf Disease Classifier on GPU")
    parser.add_argument(
        "--arch",
        type=str,
        default="cnn",
        choices=["cnn", "vgg", "resnet50"],
        help="Model architecture to train (default: cnn)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help="Maximum training epochs (default: 10)",
    )
    args = parser.parse_args()
    train(arch=args.arch, epochs=args.epochs)
