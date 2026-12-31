import pytest
import torch
from PIL import Image
from torchvision import transforms

from src.models.cnn_inference import CNNInference
from src.models.cnn_model import (
    EfficientNetB0Binary,
    create_model,
    get_model_summary,
    load_checkpoint,
    save_checkpoint,
)


def test_efficientnet_b0_frozen_backbone_and_checkpoint_round_trip(tmp_path):
    model = create_model(
        architecture="efficientnet_b0",
        pretrained=False,
        freeze_backbone=True,
        dropout=0.0,
    )
    summary = get_model_summary(model)

    assert isinstance(model, EfficientNetB0Binary)
    assert summary["architecture"] == "EfficientNet-B0"
    assert summary["backbone_frozen"] is True
    assert all(
        not param.requires_grad
        for name, param in model.backbone.named_parameters()
        if not name.startswith("classifier.")
    )
    assert all(
        param.requires_grad
        for param in model.backbone.classifier.parameters()
    )

    model.train()
    assert model.backbone.features[0][1].training is False
    assert model.backbone.classifier.training is True
    with torch.inference_mode():
        assert model(torch.zeros(1, 3, 64, 64)).shape == (1, 2)

    optimizer = torch.optim.AdamW(model.parameters())
    checkpoint_path = tmp_path / "efficientnet.pt"
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        epoch=0,
        train_loss=0.0,
        val_loss=0.0,
        val_metrics={},
        class_mapping={"0": "LPD", "1": "PD"},
        config={
            "architecture": "efficientnet_b0",
            "freeze_backbone": True,
            "dropout": 0.0,
        },
        output_path=checkpoint_path,
    )

    loaded_model, metadata = load_checkpoint(checkpoint_path, device="cpu")
    assert isinstance(loaded_model, EfficientNetB0Binary)
    assert metadata["config"]["architecture"] == "efficientnet_b0"

    image_path = tmp_path / "line.png"
    Image.new("RGB", (96, 48), color="white").save(image_path)
    inference = CNNInference(
        checkpoint_path,
        device="cpu",
        image_size=64,
    )
    result = inference.predict(image_path)
    assert result["model_type"] == "EfficientNet-B0"
    assert set(result["class_probabilities"]) == {"LPD", "PD"}

    oriented_path = tmp_path / "oriented.jpg"
    exif = Image.Exif()
    exif[274] = 8
    Image.new("RGB", (96, 48), color="white").save(oriented_path, exif=exif)
    inference.transform = transforms.ToTensor()
    assert inference.preprocess_image(oriented_path).shape == (1, 3, 96, 48)
    oriented_result = inference.predict(oriented_path)
    assert oriented_result["input_domain"]["image_geometry"] == {
        "width_px": 48,
        "height_px": 96,
        "aspect_ratio": 0.5,
    }


def test_create_model_rejects_unknown_architecture():
    with pytest.raises(ValueError, match="Unsupported architecture"):
        create_model(architecture="unknown", pretrained=False)
