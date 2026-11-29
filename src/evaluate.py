"""Model evaluation script for the Tomato Leaf Disease Classifier.

Loads the saved PyTorch model checkpoint, runs inference across the held-out
validation split, prints a per-class precision/recall/F1 classification report,
and exports a high-resolution confusion matrix heatmap to the assets directory.
"""

import json

import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix

from src.config import ASSETS_DIR, CLASS_INDICES_PATH, DISEASE_INFO, MODEL_PATH
from src.models import get_model
from src.preprocess import create_dataloaders, prepare_tomato_dataset


def evaluate() -> None:
    """Evaluate the trained model on the validation dataset and save metrics.

    Raises:
        FileNotFoundError: If the trained model checkpoint does not exist yet.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run 'python -m src.train' first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset_dir = prepare_tomato_dataset()
    _, val_loader, _ = create_dataloaders(dataset_dir)

    # Map numeric class indices to human-readable disease names for reporting
    with open(CLASS_INDICES_PATH, "r", encoding="utf-8") as f:
        idx_to_class = json.load(f)

    ordered_raw_labels = [idx_to_class[str(i)] for i in range(len(idx_to_class))]
    display_labels = [
        DISEASE_INFO.get(lbl, {}).get("display_name", lbl) for lbl in ordered_raw_labels
    ]

    # Reconstruct model architecture from checkpoint metadata and load weights
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    model = get_model(checkpoint["arch"], num_classes=checkpoint["num_classes"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    # Collect ground-truth labels and predicted class indices across validation batches
    all_preds: list[int] = []
    all_labels: list[int] = []
    with torch.no_grad():
        for images, labels in val_loader:
            outputs = model(images.to(device))
            all_preds.extend(outputs.argmax(dim=1).cpu().numpy())
            all_labels.extend(labels.numpy())

    print("\n=== Classification Report ===")
    print(classification_report(all_labels, all_preds, target_names=display_labels, digits=4))

    # Generate and export confusion matrix heatmap for documentation
    cm = confusion_matrix(all_labels, all_preds)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=display_labels,
        yticklabels=display_labels,
    )
    plt.title("Tomato Leaf Disease Classification — Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    cm_path = ASSETS_DIR / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"Saved confusion matrix to {cm_path}")


if __name__ == "__main__":
    evaluate()
