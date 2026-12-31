"""CNN model architectures for transfer learning on handwriting images."""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import EfficientNet_B0_Weights

# Ensure repository root is on sys.path
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


class ResNet18Binary(nn.Module):
    """ResNet-18 with binary classification head."""

    def __init__(
        self,
        num_classes: int = 2,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        dropout: float = 0.0,
    ):
        """Initialize the ResNet-18 binary classifier.

        Args:
            num_classes: Number of output classes (default 2 for PD/LPD).
            pretrained: Whether to use ImageNet pretrained weights.
            freeze_backbone: Whether to freeze the backbone parameters.
            dropout: Dropout rate before the final layer.
        """
        super().__init__()

        self.architecture = "resnet18"
        self.architecture_label = "ResNet-18"
        self.num_classes = num_classes
        self.head_prefix = "fc."
        self.freeze_backbone = freeze_backbone

        # Load ResNet-18
        if pretrained:
            # Try to use pretrained weights
            try:
                weights = models.ResNet18_Weights.IMAGENET1K_V1
                self.backbone = models.resnet18(weights=weights)
                self.pretrained = True
            except Exception:
                # Fallback: load without weights if pretrained not available
                self.backbone = models.resnet18(weights=None)
                self.pretrained = False
        else:
            self.backbone = models.resnet18(weights=None)
            self.pretrained = False

        # Replace the final fully connected layer
        in_features = self.backbone.fc.in_features

        if dropout > 0:
            self.backbone.fc = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_features, num_classes),
            )
        else:
            self.backbone.fc = nn.Linear(in_features, num_classes)

        # Optionally freeze backbone
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            # Unfreeze the final layer
            for param in self.backbone.fc.parameters():
                param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.backbone(x)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
            self.backbone.fc.train(mode)
        return self

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features before the final classification layer."""
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)

        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        return x


class EfficientNetB0Binary(nn.Module):
    """EfficientNet-B0 with a linear binary-classification head."""

    def __init__(
        self,
        num_classes: int = 2,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.architecture = "efficientnet_b0"
        self.architecture_label = "EfficientNet-B0"
        self.num_classes = num_classes
        self.head_prefix = "classifier."
        self.freeze_backbone = freeze_backbone

        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.efficientnet_b0(weights=weights)
        in_features = self.backbone.classifier[1].in_features
        if dropout > 0:
            self.backbone.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_features, num_classes),
            )
        else:
            self.backbone.classifier = nn.Linear(in_features, num_classes)
        self.pretrained = pretrained

        if freeze_backbone:
            for name, param in self.backbone.named_parameters():
                param.requires_grad = name.startswith(self.head_prefix)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
            self.backbone.classifier.train(mode)
        return self


def create_model(
    num_classes: int = 2,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    dropout: float = 0.0,
    device: Optional[Union[str, torch.device]] = None,
    architecture: str = "resnet18",
) -> nn.Module:
    """Create a supported binary classifier with the requested pretrained backbone.

    Args:
        num_classes: Number of output classes.
        pretrained: Whether to use ImageNet pretrained weights.
        freeze_backbone: Whether to freeze the backbone.
        dropout: Dropout rate.
        device: Device to place the model on.

    Returns:
        Initialized model.
    """
    if architecture == "resnet18":
        model = ResNet18Binary(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            dropout=dropout,
        )
    elif architecture == "efficientnet_b0":
        model = EfficientNetB0Binary(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            dropout=dropout,
        )
    else:
        raise ValueError(
            f"Unsupported architecture: {architecture!r}. "
            "Choose 'resnet18' or 'efficientnet_b0'."
        )

    if device is not None:
        model = model.to(device)

    return model


def load_checkpoint(
    checkpoint_path: Union[str, Path],
    device: Optional[Union[str, torch.device]] = None,
    num_classes: int = 2,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load a model checkpoint.

    Args:
        checkpoint_path: Path to the checkpoint file.
        device: Device to load the model on.
        num_classes: Number of classes (must match checkpoint).

    Returns:
        Tuple of (model, checkpoint_metadata).

    Raises:
        FileNotFoundError: If checkpoint doesn't exist.
        ValueError: If checkpoint is invalid or incompatible.
    """
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)

    # Load checkpoint
    checkpoint = torch.load(path, map_location=device, weights_only=False)

    # Validate checkpoint structure
    required_keys = {"model_state_dict", "class_mapping", "config"}
    missing = required_keys - set(checkpoint.keys())
    if missing:
        raise ValueError(f"Checkpoint missing required keys: {missing}")

    # Verify class mapping
    class_mapping = checkpoint["class_mapping"]
    if class_mapping != {"0": "LPD", "1": "PD"}:
        raise ValueError(f"Incompatible class mapping: {class_mapping}")

    # Get config
    config = checkpoint.get("config", {})
    dropout = config.get("dropout", 0.0)
    freeze_backbone = config.get("freeze_backbone", False)
    architecture = config.get("architecture", "resnet18")

    # Create model with matching architecture
    model = create_model(
        num_classes=num_classes,
        pretrained=False,  # We'll load weights from checkpoint
        freeze_backbone=freeze_backbone,
        dropout=dropout,
        device=device,
        architecture=architecture,
    )

    # Load state dict
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, checkpoint


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    train_loss: float,
    val_loss: float,
    val_metrics: Dict[str, float],
    class_mapping: Dict[str, str],
    config: Dict[str, Any],
    output_path: Union[str, Path],
    training_history: Optional[Dict[str, List[float]]] = None,
) -> None:
    """Save a model checkpoint with metadata.

    Args:
        model: The model to save.
        optimizer: The optimizer (for resuming training).
        epoch: Current epoch number.
        train_loss: Training loss.
        val_loss: Validation loss.
        val_metrics: Validation metrics dictionary.
        class_mapping: Class index to label mapping.
        config: Training configuration.
        output_path: Where to save the checkpoint.
        training_history: Optional training history.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_metrics": val_metrics,
        "class_mapping": class_mapping,
        "config": config,
        "training_history": training_history or {},
    }

    torch.save(checkpoint, path)


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count model parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return {
        "total": total,
        "trainable": trainable,
        "frozen": frozen,
    }


def get_model_summary(model: nn.Module) -> Dict[str, Any]:
    """Get a summary of the model architecture."""
    params = count_parameters(model)
    head_prefix = getattr(model, "head_prefix", "")
    backbone = getattr(model, "backbone", model)
    backbone_parameters = [
        param
        for name, param in backbone.named_parameters()
        if not head_prefix or not name.startswith(head_prefix)
    ]
    return {
        "architecture": getattr(model, "architecture_label", model.__class__.__name__),
        "pretrained": getattr(model, "pretrained", False),
        "num_classes": getattr(model, "num_classes", None),
        "parameters": params,
        "backbone_frozen": not any(param.requires_grad for param in backbone_parameters),
    }