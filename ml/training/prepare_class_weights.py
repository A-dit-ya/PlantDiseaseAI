
from pathlib import Path
import json
import math

import pandas as pd


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
METADATA = ROOT / "data" / "metadata"

MANIFEST = METADATA / "unified_manifest_eligible.csv"
MAPPING = METADATA / "unified_class_mapping.json"

OUTPUT_JSON = METADATA / "unified_class_weights.json"
OUTPUT_CSV = METADATA / "unified_class_weights.csv"


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(MANIFEST)

with open(MAPPING, "r", encoding="utf-8") as file:
    mapping = json.load(file)

class_to_idx = mapping["class_to_idx"]

# Use training data only. Never calculate weights from test data.
train_df = df[df["split"] == "train"].copy()

counts = (
    train_df["canonical_class"]
    .value_counts()
    .to_dict()
)

classes = sorted(
    class_to_idx,
    key=lambda name: class_to_idx[name]
)

if len(counts) != len(classes):
    raise ValueError(
        "Some classes are missing from the training split."
    )

if any(counts.get(name, 0) == 0 for name in classes):
    raise ValueError("At least one class has zero training images.")


# ============================================================
# CALCULATE SQUARE-ROOT INVERSE-FREQUENCY WEIGHTS
# ============================================================

median_count = float(
    pd.Series(counts).median()
)

raw_weights = {}

for class_name in classes:
    count = counts[class_name]

    weight = math.sqrt(median_count / count)

    # Avoid excessively large or small weights.
    weight = max(0.5, min(weight, 3.0))

    raw_weights[class_name] = weight


# Normalize weights to have mean 1.
mean_weight = sum(raw_weights.values()) / len(raw_weights)

class_weights = {
    class_name: raw_weights[class_name] / mean_weight
    for class_name in classes
}


# ============================================================
# BUILD REPORT
# ============================================================

rows = []

for class_name in classes:
    rows.append({
        "class_id": class_to_idx[class_name],
        "canonical_class": class_name,
        "train_count": counts[class_name],
        "raw_weight": raw_weights[class_name],
        "final_weight": class_weights[class_name],
    })

report = pd.DataFrame(rows)

report = report.sort_values("class_id")

report.to_csv(OUTPUT_CSV, index=False)


# ============================================================
# SAVE WEIGHTS IN JSON
# ============================================================

output = {
    "num_classes": len(classes),
    "formula": "sqrt(median_train_count / class_train_count)",
    "clipping": {
        "minimum": 0.5,
        "maximum": 3.0,
    },
    "normalization": "mean_weight_equals_1_before_normalization",
    "median_train_count": median_count,
    "class_weights": {
        str(class_to_idx[name]): class_weights[name]
        for name in classes
    },
    "class_counts": {
        str(class_to_idx[name]): counts[name]
        for name in classes
    },
}

with open(OUTPUT_JSON, "w", encoding="utf-8") as file:
    json.dump(output, file, indent=4)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\nCLASS WEIGHTS GENERATED")
print("=" * 65)

print("Number of classes:", len(classes))
print("Median training count:", median_count)
print(
    "Mean final weight:",
    sum(class_weights.values()) / len(class_weights)
)

print("\nSmallest classes:")
print(
    report.nsmallest(10, "train_count")[
        ["class_id", "canonical_class", "train_count", "final_weight"]
    ].to_string(index=False)
)

print("\nLargest classes:")
print(
    report.nlargest(10, "train_count")[
        ["class_id", "canonical_class", "train_count", "final_weight"]
    ].to_string(index=False)
)

print("\nSaved:")
print(OUTPUT_JSON)
print(OUTPUT_CSV)
