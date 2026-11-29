"""Dataset preparation, negative-class synthesis, and image preprocessing utilities.

Establishes a single preprocessing contract shared across model training,
evaluation, and Streamlit inference to prevent training-serving skew.
Constructs an 11-class dataset comprising the 10 PlantVillage tomato classes
plus a composite `Non_Tomato_Leaf` out-of-distribution (OOD) rejection class.
"""

import io
import random
import shutil
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from src.config import (
    BATCH_SIZE,
    DATA_DIR,
    EXTRACTED_DIR,
    IMG_SIZE,
    RAW_ZIP_PATH,
    SEED,
    VALIDATION_SPLIT,
)


def _add_synthetic_non_plant_images(other_dir: Path, num_images: int = 1500) -> None:
    """Populate the negative rejection directory with synthetic non-plant imagery.

    Generates four distinct visual patterns (mock UI screenshots, smooth color
    gradients, geometric grids, and random noise) so the classifier learns to
    reject non-botanical inputs such as screenshots or indoor backgrounds.

    Args:
        other_dir: Target directory for the `Non_Tomato_Leaf` class.
        num_images: Total number of synthetic negative images to generate.
    """
    rng = random.Random(SEED)
    np_rng = np.random.default_rng(SEED)
    w, h = IMG_SIZE

    for i in range(num_images):
        out_path = other_dir / f"synthetic_non_plant_{i:04d}.jpg"
        if out_path.exists():
            continue

        mode = i % 4
        if mode == 0:
            # Mock UI / screenshot (solid background + rectangular blocks / text bars)
            bg = rng.choice([(255, 255, 255), (240, 242, 246), (30, 30, 30), (18, 24, 38)])
            img = Image.new("RGB", (w, h), bg)
            draw = ImageDraw.Draw(img)
            for _ in range(rng.randint(5, 18)):
                x0, y0 = rng.randint(0, w - 40), rng.randint(0, h - 20)
                x1, y1 = x0 + rng.randint(20, 120), y0 + rng.randint(4, 25)
                color = tuple(rng.randint(0, 255) for _ in range(3))
                draw.rectangle([x0, y0, min(x1, w - 1), min(y1, h - 1)], fill=color)
        elif mode == 1:
            # Smooth vertical color gradients (walls, sky, screens)
            c1 = np_rng.integers(0, 256, size=3).astype(np.float32)
            c2 = np_rng.integers(0, 256, size=3).astype(np.float32)
            alpha = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
            arr = np.repeat((c1 * (1 - alpha) + c2 * alpha).astype(np.uint8), w, axis=1)
            img = Image.fromarray(arr)
        elif mode == 2:
            # Geometric checkerboards / grids (man-made structures)
            arr = np.zeros((h, w, 3), dtype=np.uint8)
            step = rng.randint(8, 32)
            c1 = [rng.randint(0, 255) for _ in range(3)]
            c2 = [rng.randint(0, 255) for _ in range(3)]
            for y in range(0, h, step):
                for x in range(0, w, step):
                    arr[y : y + step, x : x + step] = (
                        c1 if ((x // step + y // step) % 2 == 0) else c2
                    )
            img = Image.fromarray(arr)
        else:
            # High-frequency uniform random noise
            arr = np_rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
            img = Image.fromarray(arr)

        img.save(out_path, quality=90)


def prepare_tomato_dataset(
    zip_path: Path = RAW_ZIP_PATH,
    target_dir: Path = EXTRACTED_DIR,
    samples_per_other_class: int = 130,
    num_synthetic_non_plant: int = 1500,
) -> Path:
    """Extract PlantVillage archive and assemble the 11-class directory layout.

    Retains all 10 Tomato classes intact while consolidating a balanced sample
    from the remaining 28 non-tomato crop species plus synthetic non-plant
    imagery into a single `Non_Tomato_Leaf` rejection class.

    Args:
        zip_path: Path to the raw PlantVillage zip archive.
        target_dir: Root directory containing extracted class folders.
        samples_per_other_class: Max images sampled per non-tomato crop folder.
        num_synthetic_non_plant: Number of synthetic non-plant images to append.

    Returns:
        Path: Path to the prepared dataset directory.

    Raises:
        FileNotFoundError: If neither `target_dir` nor `zip_path` exists.
    """
    if not target_dir.exists():
        if not zip_path.exists():
            raise FileNotFoundError(
                f"Dataset archive not found at {zip_path}. "
                "Place 'plantvillage-dataset.zip' inside the data/ directory."
            )
        print(f"Extracting {zip_path} to {DATA_DIR}...")
        with ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(DATA_DIR)

    other_dir = target_dir / "Non_Tomato_Leaf"
    non_tomato_dirs = [
        d
        for d in target_dir.iterdir()
        if d.is_dir() and not d.name.startswith("Tomato") and d.name != "Non_Tomato_Leaf"
    ]

    # Pool real non-tomato crop leaves into the negative class and clean up raw folders
    if non_tomato_dirs:
        other_dir.mkdir(exist_ok=True)
        rng = random.Random(SEED)
        for folder in non_tomato_dirs:
            images = sorted(folder.glob("*"))
            selected = rng.sample(images, min(samples_per_other_class, len(images)))
            for img_path in selected:
                shutil.copy2(img_path, other_dir / f"{folder.name}_{img_path.name}")
            shutil.rmtree(folder)

    if num_synthetic_non_plant > 0:
        other_dir.mkdir(exist_ok=True)
        _add_synthetic_non_plant_images(other_dir, num_synthetic_non_plant)

    return target_dir


def get_image_transform(img_size: tuple[int, int] = IMG_SIZE) -> transforms.Compose:
    """Build the deterministic image resize and tensor normalization pipeline.

    Args:
        img_size: Target (height, width) spatial dimensions.

    Returns:
        transforms.Compose: Torchvision transform converting PIL images to [0, 1] tensors.
    """
    return transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
    ])


def create_dataloaders(
    base_dir: Path = EXTRACTED_DIR,
    img_size: tuple[int, int] = IMG_SIZE,
    batch_size: int = BATCH_SIZE,
    validation_split: float = VALIDATION_SPLIT,
    seed: int = SEED,
) -> tuple[DataLoader, DataLoader, list[str]]:
    """Create reproducible training and validation DataLoaders with CUDA memory pinning.

    Args:
        base_dir: Root directory structured for `torchvision.datasets.ImageFolder`.
        img_size: Target image dimensions.
        batch_size: Mini-batch size per iteration.
        validation_split: Fraction of dataset reserved for validation.
        seed: Random seed ensuring deterministic train/validation splits.

    Returns:
        tuple: (train_loader, val_loader, sorted list of class directory names)
    """
    transform = get_image_transform(img_size)
    full_dataset = datasets.ImageFolder(root=str(base_dir), transform=transform)
    class_names = full_dataset.classes

    # Deterministic index shuffle before partitioning into train and validation subsets
    num_samples = len(full_dataset)
    indices = list(range(num_samples))
    rng = random.Random(seed)
    rng.shuffle(indices)

    val_size = int(num_samples * validation_split)
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)

    # Use num_workers=0 on Windows to avoid multiprocessing spawn overhead between epochs
    use_cuda = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=use_cuda,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=use_cuda,
    )

    return train_loader, val_loader, class_names


def preprocess_single_image(
    image_source: str | Path | io.BytesIO,
    target_size: tuple[int, int] = IMG_SIZE,
) -> torch.Tensor:
    """Load an image file or byte stream, enforce RGB mode, and return a 4D batch tensor.

    Args:
        image_source: File path or in-memory byte stream of the input image.
        target_size: Target (height, width) dimensions.

    Returns:
        torch.Tensor: Normalized tensor of shape (1, 3, H, W).
    """
    img = Image.open(image_source)
    if img.mode != "RGB":
        img = img.convert("RGB")
    transform = get_image_transform(target_size)
    return transform(img).unsqueeze(0)
