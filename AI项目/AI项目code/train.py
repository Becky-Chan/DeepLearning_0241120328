"""Fine-tune ResNet50 for 24-class drone spectrogram recognition."""

import json
import math
import random
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LambdaLR

from config import (
    BATCH_SIZE,
    EPOCHS,
    HISTORY_PATH,
    LABEL_SMOOTHING,
    LEARNING_RATE,
    MODEL_PATH,
    NUM_CLASSES,
    OUTPUT_DIR,
    PLOT_DIR,
    SEED,
    SPLITS_PATH,
    WEIGHT_DECAY,
)
from dataset import SpectrogramDataset
from model import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loaders(batch_size: int):
    train_dataset = SpectrogramDataset("train", augment=True)
    val_dataset = SpectrogramDataset("val", augment=False)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size * 2, shuffle=False, num_workers=0, pin_memory=True
    )
    return train_loader, val_loader


def preflight_batch_size(model, criterion, device) -> int:
    for batch_size in (BATCH_SIZE, 16, 8):
        try:
            dataset = SpectrogramDataset("train", augment=False)
            loader = DataLoader(dataset, batch_size=batch_size, num_workers=0)
            x, y = next(iter(loader))
            with torch.autocast("cuda", dtype=torch.float16):
                loss = criterion(model(x.to(device)), y.to(device))
            loss.backward()
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            return batch_size
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                torch.cuda.empty_cache()
                continue
            raise
    raise RuntimeError("GPU out of memory even with batch size 8")


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    all_preds, all_labels = [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            outputs = model(images)
            loss = criterion(outputs, labels)
        if training:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        total_loss += loss.item() * labels.size(0)
        all_preds.append(outputs.argmax(dim=1).detach().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())
    targets = np.concatenate(all_labels)
    predictions = np.concatenate(all_preds)
    return {
        "loss": float(total_loss / len(targets)),
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, average="macro")),
    }


def plot_history(history) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="train loss")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="val loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(epochs, [h["train_accuracy"] for h in history], label="train accuracy")
    axes[1].plot(epochs, [h["val_accuracy"] for h in history], label="val accuracy")
    axes[1].plot(epochs, [h["val_macro_f1"] for h in history], label="val macro-F1")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("score")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "training_curves.png", dpi=130)
    plt.close(fig)


def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU is required for the configured training loop")

    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    counts = np.bincount([s["label"] for s in splits["train"]], minlength=NUM_CLASSES)
    weights = 1.0 / np.maximum(counts, 1).astype(np.float32)
    weights = torch.tensor(weights / weights.mean(), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=LABEL_SMOOTHING)

    model = build_model(device)
    batch_size = preflight_batch_size(model, criterion, device)
    print(f"batch size: {batch_size}", flush=True)

    train_loader, val_loader = make_loaders(batch_size)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    def lr_lambda(epoch):
        if epoch < 2:
            return (epoch + 1) / 2
        progress = (epoch - 2) / max(1, EPOCHS - 2)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    history = []
    best_f1 = -1.0
    for epoch in range(EPOCHS):
        scheduler.step()
        started = time.time()
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer, scaler)
        val_metrics = run_epoch(model, val_loader, criterion, device)
        record = {
            "epoch": epoch + 1,
            "lr": float(scheduler.get_last_lr()[0]),
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "seconds": round(time.time() - started, 1),
        }
        history.append(record)
        torch.save(model.state_dict(), OUTPUT_DIR / "last_model.pth")
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            torch.save(model.state_dict(), MODEL_PATH)
            marker = " * best"
        else:
            marker = ""
        print(
            f"epoch {epoch + 1:02d}/{EPOCHS} "
            f"loss {train_metrics['loss']:.4f} acc {train_metrics['accuracy']:.4f} "
            f"| val loss {val_metrics['loss']:.4f} acc {val_metrics['accuracy']:.4f} "
            f"macro-F1 {val_metrics['macro_f1']:.4f} | {record['seconds']}s{marker}",
            flush=True,
        )

    HISTORY_PATH.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_history(history)
    print(f"training finished, best val macro-F1: {best_f1:.4f}", flush=True)


if __name__ == "__main__":
    main()
