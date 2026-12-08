"""
Image encoders and the dataset that feeds them, shared by the embedding stage,
benchmark and experiment.
"""

import open_clip
import timm
import torch
from PIL import Image
from torch.utils.data import Dataset

MODELS = ["clip_b32", "dinov2_b14"]
WORKERS = 14  # DataLoader worker processes, as in the full integrity run


def load_model(name: str) -> tuple[torch.nn.Module, object]:
    """Image encoder and its own preprocessing, never a hand-written copy."""
    if name == "clip_b32":
        # OpenAI's weights were trained with QuickGELU: the plain "ViT-B-32"
        # config uses GELU and only warns about the mismatch
        model, _, transform = open_clip.create_model_and_transforms(
            "ViT-B-32-quickgelu", pretrained="openai"
        )
        model = model.visual  # image tower only: the text tower is never used
    elif name == "dinov2_b14":
        # 224 px input (257 tokens), not timm's 518 px default (1,370 tokens)
        model = timm.create_model(
            "vit_base_patch14_dinov2.lvd142m",
            pretrained=True,
            img_size=224,
            # no classifier head (already timm's default here):
            # forward returns the embedding
            num_classes=0,
        )
        # without the override, the transform keeps the 518 px default
        config = timm.data.resolve_data_config(
            {"input_size": (3, 224, 224)}, model=model
        )
        transform = timm.data.create_transform(**config)
    else:
        raise ValueError(f"Unknown model: {name}")
    return model.eval(), transform


class ImageFiles(Dataset):
    """Images decoded as in the other stages (RGB, no EXIF rotation), preprocessed."""

    def __init__(self, paths: list, transform) -> None:
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        with Image.open(self.paths[i]) as image:
            return self.transform(image.convert("RGB"))
