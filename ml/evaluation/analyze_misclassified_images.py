
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

# =====================================================
# 1. PROJECT PATHS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from ml.models.baseline_cnn import BaselineCNN

CHECKPOINT_PATH = PROJECT_ROOT / "ml/models/baseline_cnn_best.pth"

MANIFEST_PATH = (
    PROJECT_ROOT / "data/metadata/test_manifest_local.csv"
)

CLASS_MAPPING_PATH = (
    PROJECT_ROOT / "data/metadata/class_mapping.json"
)

PREDICTIONS_PATH = (
    PROJECT_ROOT / "results/test_evaluation/test_predictions.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "results/test_evaluation/misclassified_images.csv"
)

# =====================================================
# 2. DEVICE
# =====================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

if df["local_image_path"].isna().any():
    raise ValueError("Missing image paths found.")

if not df["local_image_path"].apply(
    lambda p: Path(p).is_file()
).all():
    raise FileNotFoundError("Some test images are missing.")

print("Test images:", len(df))

# =====================================================
# 5. TRANSFORMS
# Must match the original evaluation script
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
    df,
    class_to_idx,
    eval_transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)

# =====================================================
# 7. LOAD CHECKPOINT
# =====================================================

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=False
)

if checkpoint["class_to_idx"] != class_to_idx:
    raise ValueError("Checkpoint class mapping mismatch.")

model = BaselineCNN(num_classes=num_classes)

model.load_state_dict(checkpoint["model_state_dict"])

model = model.to(device)
model.eval()

print("Checkpoint loaded successfully.")
print("Checkpoint epoch:", checkpoint["epoch"])

# =====================================================
# 8. GENERATE PREDICTIONS AND CONFIDENCE
# =====================================================

all_predictions = []
all_confidences = []

with torch.inference_mode():

    for batch_idx, (images, labels) in enumerate(test_loader):

        images = images.to(device)

        outputs = model(images)

        probabilities = torch.softmax(outputs, dim=1)

        confidences, predictions = torch.max(
            probabilities, dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_confidences.extend(
            confidences.cpu().numpy()
        )

        if (batch_idx + 1) % 20 == 0:
            print(
                f"Processed {(batch_idx + 1) * 32}/"
                f"{len(test_dataset)} images"
            )

all_predictions = np.array(all_predictions)
all_confidences = np.array(all_confidences)

# =====================================================
# 9. VERIFY PREDICTION ORDER
# =====================================================

original_predictions = pd.read_csv(PREDICTIONS_PATH)

if len(original_predictions) != len(df):
    raise ValueError("Prediction and manifest row counts differ.")

if not df["class_name"].reset_index(drop=True).equals(
    original_predictions["true_label"].reset_index(drop=True)
):
    raise ValueError("True-label order mismatch!")

recomputed_labels = [
    class_names[i] for i in all_predictions
]

if not pd.Series(recomputed_labels).equals(
    original_predictions["predicted_label"].reset_index(drop=True)
):
    raise ValueError(
        "Recomputed predictions differ from saved predictions. "
        "Do not generate the report until this is investigated."
    )

print("Prediction order verified successfully.")

# =====================================================
# 10. CREATE DETAILED PREDICTION TABLE
# =====================================================

results = pd.DataFrame({
    "image_path": df["local_image_path"].values,
    "true_label": df["class_name"].values,
    "predicted_label": recomputed_labels,
    "confidence": all_confidences,
    "correct": (
        df["class_name"].values ==
        np.array(recomputed_labels)
    )
})

# Keep only incorrect predictions
misclassified = results[
    results["correct"] == False
].copy()

# Sort by confidence, highest first
misclassified = misclassified.sort_values(
    by="confidence",
    ascending=False
)

# Save CSV
misclassified.to_csv(OUTPUT_PATH, index=False)

# =====================================================
# 11. SUMMARY
# =====================================================

print("\n========== MISCLASSIFICATION ANALYSIS ==========")

print("Total test images:", len(results))
print("Correct predictions:", results["correct"].sum())
print("Incorrect predictions:", len(misclassified))

print(
    "Misclassification rate:",
    f"{len(misclassified) / len(results) * 100:.2f}%"
)

print(
    "Average confidence on incorrect predictions:",
    f"{misclassified['confidence'].mean():.4f}"
)

print("\nTop 10 high-confidence incorrect predictions:")

print(
    misclassified[
        ["true_label", "predicted_label", "confidence"]
    ].head(10).to_string(index=False)
)

print("\nSaved report to:")
print(OUTPUT_PATH)
