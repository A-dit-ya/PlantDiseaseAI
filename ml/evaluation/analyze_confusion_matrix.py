
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_ROOT / "results" / "test_evaluation"

CM_PATH = RESULTS_DIR / "confusion_matrix.csv"

# ==========================================
# 2. LOAD CONFUSION MATRIX
# ==========================================

if not CM_PATH.exists():
    raise FileNotFoundError(f"Confusion matrix not found: {CM_PATH}")

cm_df = pd.read_csv(CM_PATH, index_col=0)

cm = cm_df.to_numpy(dtype=int)

class_names = cm_df.index.tolist()

if cm.shape[0] != cm.shape[1]:
    raise ValueError("Confusion matrix must be square.")

if cm.shape[0] != len(class_names):
    raise ValueError("Class names do not match matrix dimensions.")

print("=" * 65)
print("PLANTDISEASEAI - CONFUSION MATRIX ANALYSIS")
print("=" * 65)

print("Number of classes:", len(class_names))
print("Total test predictions:", cm.sum())

# ==========================================
# 3. TOP CLASSIFICATION CONFUSIONS
# ==========================================

# Copy matrix and remove diagonal.
# Diagonal values represent correct predictions.

errors = cm.copy()
np.fill_diagonal(errors, 0)

confusion_records = []

for true_idx in range(len(class_names)):
    for pred_idx in range(len(class_names)):

        count = errors[true_idx, pred_idx]

        if count > 0:
            confusion_records.append({
                "actual_class": class_names[true_idx],
                "predicted_class": class_names[pred_idx],
                "incorrect_predictions": int(count)
            })

confusion_df = pd.DataFrame(confusion_records)

if not confusion_df.empty:

    confusion_df = confusion_df.sort_values(
        "incorrect_predictions",
        ascending=False
    )

    confusion_df.to_csv(
        RESULTS_DIR / "top_confusions_all.csv",
        index=False
    )

    print("\nTOP 15 CLASSIFICATION CONFUSIONS")
    print("-" * 65)

    print(
        confusion_df.head(15).to_string(index=False)
    )

else:
    print("\nNo classification errors found.")

# ==========================================
# 4. CLASS-WISE RECALL
# ==========================================

class_records = []

for i, class_name in enumerate(class_names):

    support = int(cm[i].sum())
    correct = int(cm[i, i])

    recall = correct / support if support > 0 else 0

    class_records.append({
        "class_name": class_name,
        "correct_predictions": correct,
        "total_images": support,
        "incorrect_predictions": support - correct,
        "recall_percent": recall * 100
    })

class_df = pd.DataFrame(class_records)

class_df = class_df.sort_values(
    "recall_percent",
    ascending=True
)

class_df.to_csv(
    RESULTS_DIR / "class_wise_recall.csv",
    index=False
)

print("\n10 CLASSES WITH LOWEST RECALL")
print("-" * 65)

print(
    class_df.head(10).round(2).to_string(index=False)
)

# ==========================================
# 5. OVERALL ERROR COUNT
# ==========================================

total_predictions = int(cm.sum())
correct_predictions = int(np.trace(cm))
incorrect_predictions = total_predictions - correct_predictions

print("\nOVERALL ERROR SUMMARY")
print("-" * 65)

print("Total predictions:", total_predictions)
print("Correct predictions:", correct_predictions)
print("Incorrect predictions:", incorrect_predictions)

print(
    "Error rate:",
    round(incorrect_predictions / total_predictions * 100, 2),
    "%"
)

# ==========================================
# 6. SAVE CONFUSION MATRIX HEATMAP
# ==========================================

fig, ax = plt.subplots(figsize=(22, 19))

im = ax.imshow(cm, interpolation="nearest", cmap="Blues")

ax.set_title(
    "PlantDiseaseAI - Test Confusion Matrix",
    fontsize=18,
    pad=20
)

ax.set_xlabel("Predicted Class", fontsize=13)
ax.set_ylabel("Actual Class", fontsize=13)

ax.set_xticks(np.arange(len(class_names)))
ax.set_yticks(np.arange(len(class_names)))

ax.set_xticklabels(
    class_names,
    rotation=90,
    fontsize=7
)

ax.set_yticklabels(
    class_names,
    fontsize=7
)

fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

plt.tight_layout()

heatmap_path = RESULTS_DIR / "confusion_matrix_heatmap.png"

plt.savefig(
    heatmap_path,
    dpi=250,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# 7. COMPLETION
# ==========================================

print("\nANALYSIS COMPLETED.")

print("\nGenerated files:")
print("- top_confusions_all.csv")
print("- class_wise_recall.csv")
print("- confusion_matrix_heatmap.png")

print("\nOutput directory:")
print(RESULTS_DIR)
