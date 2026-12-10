
from pathlib import Path

# ============================================================
# PROJECT PATHS
# ============================================================

import os
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = Path(
    os.environ.get("PLANTDISEASEAI_DATA_ROOT", str(ROOT))
)

METADATA = DATA_ROOT / "data" / "metadata"

MODELS = ROOT / "ml" / "models"
RESULTS = ROOT / "results"

MANIFEST_PATH = METADATA / "unified_manifest_eligible.csv"
CLASS_MAPPING_PATH = METADATA / "unified_class_mapping.json"
CLASS_WEIGHTS_PATH = METADATA / "unified_class_weights.json"

BEST_CHECKPOINT_PATH = (
    MODELS / "unified_resnet50_best.pth"
)

LAST_CHECKPOINT_PATH = (
    MODELS / "unified_resnet50_last.pth"
)

HISTORY_PATH = (
    RESULTS / "unified_resnet50_training_history.csv"
)


# ============================================================
# MODEL CONFIGURATION
# ============================================================

MODEL_NAME = "UnifiedResNet50"

NUM_CLASSES = 76
IMAGE_SIZE = 224
PRETRAINED = True
DROPOUT = 0.3


# ============================================================
# DATA CONFIGURATION
# ============================================================

BATCH_SIZE = 32

# Windows-safe starting value.
NUM_WORKERS = 0

PIN_MEMORY = True


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

HEAD_EPOCHS = 3
FINETUNE_EPOCHS = 30

HEAD_LEARNING_RATE = 1e-3
BACKBONE_LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4

USE_CLASS_WEIGHTS = True
USE_AMP = True

MAX_GRAD_NORM = 1.0


# ============================================================
# SCHEDULER
# ============================================================

SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 3
SCHEDULER_MIN_LR = 1e-7


# ============================================================
# EARLY STOPPING
# ============================================================

EARLY_STOPPING_PATIENCE = 7
MIN_EPOCHS_BEFORE_STOPPING = 8


# ============================================================
# REPRODUCIBILITY
# ============================================================

RANDOM_SEED = 42


# ============================================================
# DEVICE
# ============================================================

import torch

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_AMP = USE_AMP and DEVICE.type == "cuda"


if __name__ == "__main__":

    print("Unified ResNet50 Training Configuration")
    print("=" * 55)

    print("Device:", DEVICE)
    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print("Classes:", NUM_CLASSES)
    print("Image size:", IMAGE_SIZE)
    print("Batch size:", BATCH_SIZE)

    print("Head epochs:", HEAD_EPOCHS)
    print("Fine-tuning epochs:", FINETUNE_EPOCHS)

    print("Head learning rate:", HEAD_LEARNING_RATE)
    print("Backbone learning rate:", BACKBONE_LEARNING_RATE)

    print("Class weights:", USE_CLASS_WEIGHTS)
    print("Mixed precision:", USE_AMP)

    print("Best checkpoint:", BEST_CHECKPOINT_PATH)
