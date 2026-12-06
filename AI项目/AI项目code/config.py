from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(
    r"D:\DaChuang\dronerfb-spectra-rf-spectrogram-dataset-drone-recognition\DroneRFb-Spectra\Data"
)

CACHE_DIR = PROJECT_ROOT / "cache"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEMO_DIR = OUTPUT_DIR / "demo_images"
DEMO_NPY_DIR = OUTPUT_DIR / "demo_npy"
PLOT_DIR = OUTPUT_DIR / "plots"

CACHE_IMAGES = CACHE_DIR / "images_uint8.npy"
SPLITS_PATH = CACHE_DIR / "splits.json"
LABELS_PATH = PROJECT_ROOT / "labels.json"
MODEL_PATH = OUTPUT_DIR / "best_model.pth"
HISTORY_PATH = OUTPUT_DIR / "training_history.json"
METRICS_PATH = OUTPUT_DIR / "metrics.json"

LABELS = {
    0: "背景/无无人机",
    1: "DJI Phantom 3",
    2: "DJI Phantom 4 Pro",
    3: "DJI MATRICE 200",
    4: "DJI MATRICE 100",
    5: "DJI Air 2S",
    6: "DJI Mini 3 Pro",
    7: "DJI Inspire 2",
    8: "DJI Mavic Pro",
    9: "DJI Mini 2",
    10: "DJI Mavic 3",
    11: "DJI MATRICE 300",
    12: "DJI Phantom 4 Pro RTK",
    13: "DJI MATRICE 30T",
    14: "DJI AVATA",
    15: "DJI DIY",
    16: "DJI MATRICE 600 Pro",
    17: "VBar",
    18: "FrSky X20",
    19: "Futuba T16IZ",
    20: "Taranis Plus",
    21: "RadioLink AT9S",
    22: "Futaba T14SG",
    23: "Skydroid",
}
NUM_CLASSES = len(LABELS)

SEED = 42
IMAGE_SIZE = 224
EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
COLORMAP = "jet"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

for directory in (CACHE_DIR, OUTPUT_DIR, DEMO_DIR, DEMO_NPY_DIR, PLOT_DIR):
    directory.mkdir(parents=True, exist_ok=True)


def load_labels() -> dict[int, str]:
    return {int(k): v for k, v in json.loads(LABELS_PATH.read_text(encoding="utf-8")).items()}
