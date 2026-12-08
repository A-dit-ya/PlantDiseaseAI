
import sys
import json
from pathlib import Path

import pandas as pd
import torch

from torch.utils.data import DataLoader, Subset
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
)

# --------------------------------------------------
# 1. Configure project import path
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from ml.models.baseline_cnn import BaselineCNN
from ml.datasets.plantdoc_dataset import PlantDocDataset
from ml.preprocessing.plantdoc_transforms import eval_transform


# --------------------------------------------------
# 2. Configuration
# --------------------------------------------------

CHECKPOINT_PATH = PROJECT_ROOT / "ml/models/baseline_cnn_best.pth"

MANIFEST_PATH = (
    PROJECT_ROOT / "data/metadata/plantdoc_manifest_train_val_test.csv"
)

PLANTDOC_MAPPING_PATH = (
    PROJECT_ROOT / "data/metadata/plantdoc_class_mapping.json"
)

OUTPUT_DIR = PROJECT_ROOT / "results/cross_dataset_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
NUM_WORKERS = 0
HIGH_CONFIDENCE_THRESHOLD = 0.80

DEVICE = torch.device("cpu")


# --------------------------------------------------
# 3. Compatible PlantDoc -> PlantVillage mappings
# --------------------------------------------------

plantdoc_to_plantvillage = {
    "Apple Scab Leaf": "Apple___Apple_scab",

    "Corn Gray leaf spot":
        "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",

    "Corn rust leaf": "Corn_(maize)___Common_rust_",

    "Potato leaf early blight": "Potato___Early_blight",

    "Potato leaf late blight": "Potato___Late_blight",

    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",

    "Tomato Early blight leaf": "Tomato___Early_blight",

    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",

    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",

    "Tomato leaf late blight": "Tomato___Late_blight",

    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",

    "Tomato mold leaf": "Tomato___Leaf_Mold",

    "grape leaf black rot": "Grape___Black_rot",
}


# --------------------------------------------------
# 4. Load checkpoint and mappings
# --------------------------------------------------

print("Loading checkpoint...")

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=True
)

plantvillage_class_to_idx = checkpoint["class_to_idx"]

plantvillage_idx_to_class = {
    idx: name
    for name, idx in plantvillage_class_to_idx.items()
}

with open(PLANTDOC_MAPPING_PATH, "r", encoding="utf-8") as f:
    plantdoc_class_to_idx = json.load(f)

if len(plantvillage_class_to_idx) != 38:
    raise ValueError("Expected exactly 38 PlantVillage classes.")

plantdoc_idx_to_pv_idx = {}

for plantdoc_name, pv_name in plantdoc_to_plantvillage.items():

    if plantdoc_name not in plantdoc_class_to_idx:
        raise ValueError(f"Missing PlantDoc class: {plantdoc_name}")

    if pv_name not in plantvillage_class_to_idx:
        raise ValueError(f"Missing PlantVillage class: {pv_name}")

    plantdoc_idx = plantdoc_class_to_idx[plantdoc_name]
    pv_idx = plantvillage_class_to_idx[pv_name]

    plantdoc_idx_to_pv_idx[plantdoc_idx] = pv_idx

print("Checkpoint loaded successfully.")
print("PlantVillage classes:", len(plantvillage_class_to_idx))
print("Compatible classes:", len(plantdoc_idx_to_pv_idx))


# --------------------------------------------------
# 5. Load PlantDoc test dataset
# --------------------------------------------------

print("\nLoading PlantDoc test dataset...")

test_dataset = PlantDocDataset(
    manifest_path=MANIFEST_PATH,
    mapping_path=PLANTDOC_MAPPING_PATH,
    split="test",
    transform=eval_transform
)

selected_indices = [
    i
    for i, class_name in enumerate(test_dataset.df["class_name"])
    if class_name in plantdoc_to_plantvillage
]

if not selected_indices:
    raise ValueError("No compatible PlantDoc test images found.")

selected_dataset = Subset(
    test_dataset,
    selected_indices
)

test_loader = DataLoader(
    selected_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS
)

selected_rows = (
    test_dataset.df
    .iloc[selected_indices]
    .reset_index(drop=True)
)

print("Total PlantDoc test images:", len(test_dataset))
print("Selected compatible test images:", len(selected_dataset))


# --------------------------------------------------
# 6. Load original PlantVillage CNN
# --------------------------------------------------

print("\nLoading original PlantVillage CNN...")

model = BaselineCNN(num_classes=38)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.to(DEVICE)
model.eval()

print("Model loaded successfully.")


# --------------------------------------------------
# 7. Run inference and calculate confidence
# --------------------------------------------------

print("\nRunning cross-dataset evaluation...")

y_true = []
y_pred = []
prediction_records = []

row_position = 0

with torch.no_grad():

    for images, plantdoc_labels in test_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        # Convert logits into probabilities
        probabilities = torch.softmax(outputs, dim=1)

        # Get predicted class and its confidence
        confidence_values, predicted_labels = torch.max(
            probabilities,
            dim=1
        )

        for i in range(len(plantdoc_labels)):

            true_label = plantdoc_labels[i].item()
            predicted_label = predicted_labels[i].item()

            confidence = confidence_values[i].item()

            # Map PlantDoc ground truth to PlantVillage index
            true_pv_label = plantdoc_idx_to_pv_idx[true_label]

            # Probability assigned to the correct class
            true_class_probability = probabilities[
                i, true_pv_label
            ].item()

            confidence_gap = (
                confidence - true_class_probability
            )

            is_correct = predicted_label == true_pv_label

            row = selected_rows.iloc[row_position]

            predicted_class_name = (
                plantvillage_idx_to_class[predicted_label]
            )

            true_class_name = (
                plantvillage_idx_to_class[true_pv_label]
            )

            prediction_records.append({

                "image_path": row["image_path"],

                "plantdoc_class": row["class_name"],

                "true_plantvillage_class": true_class_name,

                "predicted_plantvillage_class":
                    predicted_class_name,

                "confidence": confidence,

                "true_class_probability":
                    true_class_probability,

                "confidence_gap": confidence_gap,

                "correct": is_correct,

                "high_confidence":
                    confidence >= HIGH_CONFIDENCE_THRESHOLD
            })

            y_true.append(true_pv_label)
            y_pred.append(predicted_label)

            row_position += 1


# --------------------------------------------------
# 8. Calculate overall metrics
# --------------------------------------------------

target_indices = list(plantdoc_idx_to_pv_idx.values())

accuracy = accuracy_score(y_true, y_pred)

precision, recall, f1, support = precision_recall_fscore_support(
    y_true,
    y_pred,
    labels=target_indices,
    zero_division=0
)

macro_precision = precision.mean()
macro_recall = recall.mean()
macro_f1 = f1.mean()

correct_predictions = sum(
    true == pred
    for true, pred in zip(y_true, y_pred)
)

incorrect_predictions = len(y_true) - correct_predictions

print("\n========== CROSS-DATASET RESULTS ==========")

print("Total evaluated images:", len(y_true))
print("Correct predictions:", correct_predictions)
print("Incorrect predictions:", incorrect_predictions)

print(f"Accuracy: {accuracy:.4f}")
print(f"Macro Precision: {macro_precision:.4f}")
print(f"Macro Recall: {macro_recall:.4f}")
print(f"Macro F1: {macro_f1:.4f}")


# --------------------------------------------------
# 9. Create prediction DataFrame
# --------------------------------------------------

predictions_df = pd.DataFrame(prediction_records)


# --------------------------------------------------
# 10. Save classification report
# --------------------------------------------------

target_names = [
    plantvillage_idx_to_class[idx]
    for idx in target_indices
]

report = classification_report(
    y_true,
    y_pred,
    labels=target_indices,
    target_names=target_names,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    OUTPUT_DIR / "classification_report.csv"
)


# --------------------------------------------------
# 11. Save confusion matrix
# --------------------------------------------------

confusion = pd.DataFrame(
    0,
    index=target_names,
    columns=target_names + ["Other_or_unmapped"]
)

for true_label, predicted_label in zip(y_true, y_pred):

    true_name = plantvillage_idx_to_class[true_label]

    if predicted_label in target_indices:
        predicted_name = plantvillage_idx_to_class[predicted_label]
    else:
        predicted_name = "Other_or_unmapped"

    confusion.loc[true_name, predicted_name] += 1

confusion.to_csv(
    OUTPUT_DIR / "confusion_matrix.csv"
)


# --------------------------------------------------
# 12. Save all predictions
# --------------------------------------------------

predictions_df.to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index=False
)


# --------------------------------------------------
# 13. Save misclassified predictions
# --------------------------------------------------

misclassified_df = predictions_df[
    predictions_df["correct"] == False
].copy()

misclassified_df.to_csv(
    OUTPUT_DIR / "misclassified_predictions.csv",
    index=False
)


# --------------------------------------------------
# 14. Save high-confidence misclassifications
# --------------------------------------------------

high_confidence_errors = misclassified_df[
    misclassified_df["confidence"] >= HIGH_CONFIDENCE_THRESHOLD
].copy()

high_confidence_errors = high_confidence_errors.sort_values(
    by="confidence",
    ascending=False
)

high_confidence_errors.to_csv(
    OUTPUT_DIR / "high_confidence_misclassified.csv",
    index=False
)


# --------------------------------------------------
# 15. Save overall metrics
# --------------------------------------------------

metrics = {

    "checkpoint_epoch": int(checkpoint["epoch"]),

    "checkpoint_validation_accuracy":
        float(checkpoint["val_accuracy"]),

    "total_plantdoc_test_images": len(test_dataset),

    "evaluated_images": len(y_true),

    "compatible_classes": len(plantdoc_idx_to_pv_idx),

    "accuracy": float(accuracy),

    "macro_precision": float(macro_precision),

    "macro_recall": float(macro_recall),

    "macro_f1": float(macro_f1),

    "correct_predictions": int(correct_predictions),

    "incorrect_predictions": int(incorrect_predictions),

    "high_confidence_threshold":
        HIGH_CONFIDENCE_THRESHOLD,

    "high_confidence_misclassifications":
        len(high_confidence_errors),

    "mean_prediction_confidence":
        float(predictions_df["confidence"].mean()),

    "mean_true_class_probability":
        float(predictions_df["true_class_probability"].mean())
}

with open(
    OUTPUT_DIR / "test_metrics.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(metrics, f, indent=4)


# --------------------------------------------------
# 16. Final output
# --------------------------------------------------

print("\n========== CONFIDENCE ANALYSIS ==========")

print(
    "Mean prediction confidence:",
    f"{predictions_df['confidence'].mean():.4f}"
)

print(
    "Mean true-class probability:",
    f"{predictions_df['true_class_probability'].mean():.4f}"
)

print(
    "High-confidence incorrect predictions:",
    len(high_confidence_errors)
)

print("\nEvaluation completed successfully!")

print("Results saved in:")
print(OUTPUT_DIR)

print("\nNew files:")
print("- misclassified_predictions.csv")
print("- high_confidence_misclassified.csv")
