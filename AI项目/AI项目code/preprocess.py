import numpy as np
import torch
import matplotlib
from PIL import Image
from torchvision import transforms

from config import (
    COLORMAP,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
)

_CMAP = matplotlib.colormaps[COLORMAP]
_LUT = (_CMAP(np.arange(256))[:, :3] * 255).astype(np.uint8)


def normalize_array(arr) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    a = np.nan_to_num(a, nan=0.0, posinf=1.0, neginf=0.0)
    low, high = np.percentile(a, (1, 99))
    if high > low + 1e-8:
        a = (a - low) / (high - low)
    else:
        a = np.zeros_like(a)
    return np.clip(a, 0.0, 1.0)


def array_to_pil(arr, size=None) -> Image.Image:
    a = normalize_array(arr)
    indexed = (a * 255).astype(np.uint8)
    rgb = _LUT[indexed]
    image = Image.fromarray(rgb, mode="RGB")
    if size is not None:
        image = image.resize((size, size), Image.Resampling.BILINEAR)
    return image


def npy_to_pil(path, size=None) -> Image.Image:
    return array_to_pil(np.load(path), size=size)


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    if image.mode != "RGB":
        image = image.convert("RGB")
    tensor = transforms.functional.resize(
        transforms.functional.to_tensor(image),
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=transforms.InterpolationMode.BILINEAR,
    )
    return transforms.functional.normalize(tensor, IMAGENET_MEAN, IMAGENET_STD).unsqueeze(0)


def crop_white_border(image: Image.Image, threshold: int = 245, min_keep: float = 0.5) -> Image.Image:
    gray = np.asarray(image.convert("L"))
    mask = gray < threshold
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if rows.size == 0 or cols.size == 0:
        return image
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    left, right = int(cols[0]), int(cols[-1]) + 1
    height, width = gray.shape
    if bottom - top < height * min_keep or right - left < width * min_keep:
        return image
    return image.crop((left, top, right, bottom))
