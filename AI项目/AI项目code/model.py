from pathlib import Path

import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

from config import MODEL_PATH, NUM_CLASSES


def build_model(device: torch.device | None = None, pretrained: bool = True) -> nn.Module:
    if pretrained:
        try:
            model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
            print("ImageNet pretrained weights loaded", flush=True)
        except Exception as exc:
            print(f"Pretrained weights unavailable ({exc}); using random initialization", flush=True)
            model = resnet50(weights=None)
    else:
        model = resnet50(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(model.fc.in_features, NUM_CLASSES),
    )
    if device is not None:
        model = model.to(device)
    return model


def load_best_model(device: torch.device, path: Path = MODEL_PATH) -> nn.Module:
    model = build_model(device, pretrained=False)
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model
