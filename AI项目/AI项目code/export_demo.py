"""Export clean spectrogram images and a few raw .npy files for the live demo."""

import json
import shutil

import numpy as np
from PIL import Image, ImageDraw

from config import (
    DATA_ROOT,
    DEMO_DIR,
    DEMO_NPY_DIR,
    LABELS_PATH,
    PLOT_DIR,
    SPLITS_PATH,
)
from preprocess import array_to_pil

SELECTED_CLASSES = [0, 1, 3, 5, 6, 10, 14, 17, 18, 23]


def ascii_name(label: int, name: str) -> str:
    if label == 0:
        return "background"
    return name.replace("DJI ", "").replace(" ", "_").replace("/", "_")


def main() -> None:
    labels = {int(k): v for k, v in json.loads(LABELS_PATH.read_text(encoding="utf-8")).items()}
    test = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))["test"]
    records = []

    for label in SELECTED_CLASSES:
        candidates = [s for s in test if s["label"] == label][:2]
        if not candidates:
            raise RuntimeError(f"No test sample for class {label}")
        for number, sample in enumerate(candidates, start=1):
            image = array_to_pil(np.load(DATA_ROOT / sample["path"]))
            filename = f"{label:02d}_{ascii_name(label, labels[label])}_{number}.png"
            image.save(DEMO_DIR / filename)
            records.append(
                {
                    "file": filename,
                    "label": label,
                    "name": labels[label],
                    "source": sample["path"],
                }
            )
            if number == 1:
                npy_name = f"{label:02d}_{ascii_name(label, labels[label])}.npy"
                shutil.copyfile(DATA_ROOT / sample["path"], DEMO_NPY_DIR / npy_name)

    (DEMO_DIR / "index.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    thumb_w, thumb_h, cols = 180, 150, 5
    rows = (len(records) + cols - 1) // cols
    gallery = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + 22)), "white")
    draw = ImageDraw.Draw(gallery)
    for i, record in enumerate(records):
        image = Image.open(DEMO_DIR / record["file"]).resize((thumb_w - 8, thumb_h - 8))
        x = (i % cols) * thumb_w + 4
        y = (i // cols) * (thumb_h + 22) + 4
        gallery.paste(image, (x, y))
        draw.text((x, y + thumb_h - 4), ascii_name(record["label"], record["name"])[:24], fill="black")
    gallery.save(PLOT_DIR / "demo_gallery.png")

    print(f"exported {len(records)} demo images and {len(SELECTED_CLASSES)} npy samples", flush=True)


if __name__ == "__main__":
    main()
