"""Model architecture definitions and factory for tomato disease classification.

Provides three convolutional architectures evaluated during benchmarking:
1. CustomCNN: A lightweight 2-block baseline ConvNet trained from scratch.
2. VGG-16: ImageNet-pretrained backbone with frozen convolutional features.
3. ResNet50: ImageNet-pretrained residual network with selective top-layer fine-tuning.
"""

import torch
import torch.nn as nn
from torchvision import models


class CustomCNN(nn.Module):
    """Lightweight 2-block convolutional network trained from scratch.

    Expects 224x224 RGB input tensors. Spatial dimensions progress through
    two unpadded 3x3 conv + 2x2 max-pool blocks: 224 -> 222 -> 111 -> 109 -> 54,
    producing a flattened feature vector of 64 * 54 * 54 = 186,624 units.
    """

    def __init__(self, num_classes: int = 11) -> None:
        """Initialize convolutional feature extractor and dense classification head.

        Args:
            num_classes: Number of target output classes (10 diseases/healthy + 1 OOD).
        """
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 54 * 54, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw class logits for a batch of input images."""
        return self.classifier(self.features(x))


def get_model(architecture: str, num_classes: int = 11) -> nn.Module:
    """Instantiate a classification model by architecture identifier.

    Args:
        architecture: Model name ('cnn', 'vgg', or 'resnet50').
        num_classes: Number of target output classes.

    Returns:
        nn.Module: Initialized PyTorch model ready for device placement.

    Raises:
        ValueError: If an unsupported architecture name is provided.
    """
    key = architecture.lower()

    if key == "cnn":
        return CustomCNN(num_classes=num_classes)

    if key == "vgg":
        model = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
        # Freeze pretrained convolutional extractor to prevent overfitting and cut VRAM usage
        for param in model.features.parameters():
            param.requires_grad = False
        # Replace the heavy 4096-unit VGG classifier with a compact regularized head
        model.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )
        return model

    if key == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        # Freeze early residual stages while keeping the final bottleneck layers trainable
        for param in list(model.parameters())[:-30]:
            param.requires_grad = False
        model.fc = nn.Sequential(
            nn.Linear(model.fc.in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )
        return model

    raise ValueError(
        f"Unknown architecture '{architecture}'. Choose from ['cnn', 'vgg', 'resnet50']."
    )
