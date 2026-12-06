"""Convert the .npy spectrograms into a compact RGB cache and create stratified splits."""

import json

import numpy as np

from config import (
    CACHE_IMAGES,
    DATA_ROOT,
    IMAGE_SIZE,
    NUM_CLASSES,
    SEED,
    SPLITS_PATH,
    TRAIN_RATIO,
    VAL_RATIO,
)
from preprocess import array_to_pil


def main() -> None:
    rng = np.random.default_rng(SEED)
    samples = []
    for label in range(NUM_CLASSES):
        folder = DATA_ROOT / str(label)
        files = sorted(folder.glob("*.npy"))
        if not files:
            raise RuntimeError(f"No .npy files in {folder}")
        for path in files:
            samples.append(
                {
                    "index": len(samples),
                    "label": label,
                    "path": path.relative_to(DATA_ROOT).as_posix(),
                }
            )

    splits = {"train": [], "val": [], "test": []}
    for label in range(NUM_CLASSES):
        class_samples = [s for s in samples if s["label"] == label]
        rng.shuffle(class_samples)
        n = len(class_samples)
        n_train = int(n * TRAIN_RATIO)
        n_val = int(n * VAL_RATIO)
        splits["train"].extend(class_samples[:n_train])
        splits["val"].extend(class_samples[n_train : n_train + n_val])
        splits["test"].extend(class_samples[n_train + n_val :])
    for split in splits.values():
        rng.shuffle(split)

    SPLITS_PATH.write_text(json.dumps(splits, ensure_ascii=False, indent=2), encoding="utf-8")

    total = len(samples)
    images = np.lib.format.open_memmap(
        str(CACHE_IMAGES), mode="w+", dtype=np.uint8, shape=(total, IMAGE_SIZE, IMAGE_SIZE, 3)
    )
    for i, sample in enumerate(samples):
        array = np.load(DATA_ROOT / sample["path"], mmap_mode="r")
        image = array_to_pil(array, size=IMAGE_SIZE)
        images[i] = np.asarray(image, dtype=np.uint8)
        if (i + 1) % 1000 == 0 or i + 1 == total:
            print(f"converted {i + 1}/{total}", flush=True)
    images.flush()
    del images

    print("split sizes:", {k: len(v) for k, v in splits.items()}, flush=True)
    print("cache:", CACHE_IMAGES, flush=True)


if __name__ == "__main__":
    main()
