import json

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from config import (
    CACHE_IMAGES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SPLITS_PATH,
)


class SpectrogramDataset(Dataset):
    def __init__(self, split: str, augment: bool = False):
        self.samples = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))[split]
        self.images = np.load(CACHE_IMAGES, mmap_mode="r")
        self.augment = augment
        self.jitter = transforms.ColorJitter(
            brightness=0.15, contrast=0.15, saturation=0.15, hue=0.02
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        item = self.samples[index]
        array = np.array(self.images[item["index"]], dtype=np.uint8, copy=True)
        tensor = torch.from_numpy(array).permute(2, 0, 1).float().div_(255.0)
        if self.augment:
            tensor = self.jitter(tensor)
        tensor = transforms.functional.normalize(tensor, IMAGENET_MEAN, IMAGENET_STD)
        return tensor, int(item["label"])
