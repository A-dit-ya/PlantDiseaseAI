
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =====================================================
# 1. PROJECT PATHS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from ml.models.baseline_cnn import BaselineCNN

CHECKPOINT_PATH = (
    PROJECT_ROOT / "ml" / "models" / "baseline_cnn_best.pth"
)

MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "metadata" / "test_manifest_local.csv"
)

CLASS_MAPPING_PATH = (
    PROJECT_ROOT / "data" / "metadata" / "class_mapping.json"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "test_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =====================================================
# 2. DEVICE
# =====================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 55)
print("BASELINE CNN - FINAL TEST EVALUATION")
print("=" * 55)

print("Device:", device)

# =====================================================
# 3. LOAD CLASS MAPPING
# =====================================================

with open(CLASS_MAPPING_PATH, "r", encoding="utf-8") as f:
    class_to_idx = json.load(f)

class_names = [
    name for name, idx in
    sorted(class_to_idx.items(), key=lambda item: item[1])
]

num_classes = len(class_to_idx)

print("Number of classes:", num_classes)

# =====================================================
# 4. LOAD TEST MANIFEST
# =====================================================

df = pd.read_csv(MANIFEST_PATH)

required_columns = {"local_image_path", "class_name"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"Manifest must contain columns: {required_columns}"
    )

if df["local_image_path"].isna().any():
    raise ValueError("Some local image paths are empty.")

if df["class_name"].isna().any():
    raise ValueError("Some class labels are empty.")

unknown_classes = set(df["class_name"]) - set(class_to_idx)

if unknown_classes:
    raise ValueError(f"Unknown classes: {unknown_classes}")

missing_paths = [
    p for p in df["local_image_path"]
    if not Path(p).is_file()
]

if missing_paths:
    raise FileNotFoundError(
        f"{len(missing_paths)} test images are missing."
    )

print("Test images:", len(df))
print("All test image paths verified.")

# =====================================================
# 5. EVALUATION TRANSFORM
# =====================================================

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
])

# =====================================================
# 6. TEST DATASET
# =====================================================

class PlantVillageTestDataset(Dataset):

    def __init__(self, dataframe, class_mapping, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.class_mapping = class_mapping
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image_path = row["local_image_path"]
        class_name = row["class_name"]

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = self.class_mapping[class_name]

        return image, label


test_dataset = PlantVillageTestDataset(
    dataframe=df,
    class_mapping=class_to_idx,
    transform=eval_transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)

print("Test DataLoader created.")
print("Test batches:", len(test_loader))

# =====================================================
# 7. LOAD TRAINED CHECKPOINT
# =====================================================

if not CHECKPOINT_PATH.is_file():
    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT_PATH}"
    )

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=False
)

if "model_state_dict" not in checkpoint:
    raise KeyError("Checkpoint has no model_state_dict.")

checkpoint_mapping = checkpoint.get("class_to_idx")

if checkpoint_mapping is None:
    raise KeyError("Checkpoint has no class_to_idx mapping.")

if checkpoint_mapping != class_to_idx:
    raise ValueError(
        "Checkpoint and JSON class mappings do not match!"
    )

model = BaselineCNN(num_classes=num_classes)

model.load_state_dict(checkpoint["model_state_dict"])

model = model.to(device)
model.eval()

print("\nModel loaded successfully.")
print("Checkpoint epoch:", checkpoint["epoch"])
print("Checkpoint validation accuracy:", checkpoint["val_accuracy"])

# =====================================================
# 8. EVALUATE TEST SET
# =====================================================

criterion = nn.CrossEntropyLoss(reduction="sum")

all_labels = []
all_predictions = []

total_loss = 0.0
total_images = 0

print("\nStarting test evaluation...")

with torch.inference_mode():

    for batch_idx, (images, labels) in enumerate(test_loader):

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        loss = criterion(outputs, labels)

        predictions = torch.argmax(outputs, dim=1)

        total_loss += loss.item()
        total_images += labels.size(0)

        all_labels.extend(labels.cpu().numpy())
        all_predictions.extend(predictions.cpu().numpy())

        if (batch_idx + 1) % 20 == 0:
            print(
                f"Processed {total_images}/{len(test_dataset)} images"
            )

# =====================================================
# 9. CALCULATE METRICS
# =====================================================

all_labels = np.array(all_labels)
all_predictions = np.array(all_predictions)

test_loss = total_loss / total_images

test_accuracy = accuracy_score(
    all_labels,
    all_predictions
)

report = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(num_classes)),
    target_names=class_names,
    zero_division=0,
    output_dict=True
)

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(num_classes))
)

print("\n" + "=" * 55)
print("FINAL TEST RESULTS")
print("=" * 55)

print(f"Test images: {total_images}")
print(f"Test loss: {test_loss:.6f}")
print(f"Test accuracy: {test_accuracy * 100:.2f}%")

print("\nClassification Report:\n")

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=list(range(num_classes)),
        target_names=class_names,
        zero_division=0
    )
)

# =====================================================
# 10. SAVE RESULTS
# =====================================================

metrics = {
    "checkpoint_epoch": int(checkpoint["epoch"]),
    "validation_accuracy": float(checkpoint["val_accuracy"]),
    "test_images": int(total_images),
    "test_loss": float(test_loss),
    "test_accuracy": float(test_accuracy),
    "test_accuracy_percent": float(test_accuracy * 100),
    "macro_precision": float(report["macro avg"]["precision"]),
    "macro_recall": float(report["macro avg"]["recall"]),
    "macro_f1": float(report["macro avg"]["f1-score"]),
    "weighted_f1": float(report["weighted avg"]["f1-score"])
}

with open(OUTPUT_DIR / "test_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

pd.DataFrame(report).transpose().to_csv(
    OUTPUT_DIR / "classification_report.csv"
)

pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names
).to_csv(OUTPUT_DIR / "confusion_matrix.csv")

pd.DataFrame({
    "true_label": [class_names[i] for i in all_labels],
    "predicted_label": [class_names[i] for i in all_predictions],
    "correct": all_labels == all_predictions
}).to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index=False
)

print("\nEvaluation files saved in:")
print(OUTPUT_DIR)

print("\nSaved files:")
for file in OUTPUT_DIR.iterdir():
    print("-", file.name)

print("\nTEST EVALUATION COMPLETED SUCCESSFULLY.")
