"""Evaluate the best checkpoint on the held-out test set."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from config import (
    LABELS_PATH,
    METRICS_PATH,
    NUM_CLASSES,
    PLOT_DIR,
    SPLITS_PATH,
)
from dataset import SpectrogramDataset
from model import load_best_model


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = {int(k): v for k, v in json.loads(LABELS_PATH.read_text(encoding="utf-8")).items()}
    model = load_best_model(device)

    dataset = SpectrogramDataset("test")
    loader = DataLoader(dataset, batch_size=64, num_workers=0, shuffle=False)
    probabilities, predictions, targets = [], [], []
    with torch.no_grad():
        for images, batch_labels in loader:
            outputs = model(images.to(device))
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            probabilities.append(probs)
            predictions.extend(probs.argmax(axis=1).tolist())
            targets.extend(batch_labels.tolist())

    probabilities = np.vstack(probabilities)
    predictions = np.asarray(predictions)
    targets = np.asarray(targets)
    top5_hits = sum(
        target in np.argsort(probs)[-5:].tolist()
        for target, probs in zip(targets, probabilities)
    )
    report = classification_report(
        targets,
        predictions,
        labels=list(range(NUM_CLASSES)),
        target_names=[labels[i] for i in range(NUM_CLASSES)],
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(targets, predictions, labels=list(range(NUM_CLASSES)))
    metrics = {
        "test_samples": int(len(targets)),
        "accuracy": float(accuracy_score(targets, predictions)),
        "top5_accuracy": float(top5_hits / len(targets)),
        "macro_f1": float(f1_score(targets, predictions, average="macro")),
        "classification_report": report,
    }
    METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    short_names = []
    for i in range(NUM_CLASSES):
        name = "background" if i == 0 else labels[i]
        short_names.append(f"{i}:{name[:14]}")
    fig, ax = plt.subplots(figsize=(16, 14))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(NUM_CLASSES), short_names, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(NUM_CLASSES), short_names, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix - test set")
    fig.colorbar(image, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "confusion_matrix.png", dpi=130)
    plt.close(fig)

    print(
        f"test accuracy {metrics['accuracy']:.4f} | "
        f"top-5 {metrics['top5_accuracy']:.4f} | macro-F1 {metrics['macro_f1']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
