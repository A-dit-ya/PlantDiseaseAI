
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
METADATA = ROOT / "data" / "metadata"

MANIFEST = METADATA / "unified_manifest_eligible.csv"
MAPPING = METADATA / "unified_class_mapping.json"

OUTPUT_CSV = METADATA / "unified_class_imbalance_report.csv"
OUTPUT_JSON = METADATA / "unified_class_imbalance_summary.json"

SPLITS = ["train", "validation", "test"]


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(MANIFEST)

with open(MAPPING, "r", encoding="utf-8") as file:
    mapping = json.load(file)

class_to_idx = mapping["class_to_idx"]

classes = sorted(class_to_idx.keys())

print("Total unique eligible images:", len(df))
print("Total classes:", len(classes))


# --------------------------------------------------
# 2. COUNT IMAGES PER CLASS AND SPLIT
# --------------------------------------------------

counts = (
    df.groupby(["canonical_class", "split"])
    .size()
    .unstack(fill_value=0)
)

counts = counts.reindex(
    index=classes,
    columns=SPLITS,
    fill_value=0
)

report = counts.copy()

report.insert(
    0,
    "class_id",
    [class_to_idx[name] for name in report.index]
)

report["total"] = report[SPLITS].sum(axis=1)

report["train_percentage"] = (
    report["train"] / report["train"].sum() * 100
)

report.index.name = "canonical_class"

report = report.sort_values("train")

report.to_csv(OUTPUT_CSV)


# --------------------------------------------------
# 3. CALCULATE IMBALANCE STATISTICS
# --------------------------------------------------

train_counts = report["train"]

min_count = int(train_counts.min())
max_count = int(train_counts.max())

summary = {
    "total_images": int(len(df)),
    "num_classes": int(len(classes)),
    "train_images": int(report["train"].sum()),
    "validation_images": int(report["validation"].sum()),
    "test_images": int(report["test"].sum()),
    "minimum_train_images": min_count,
    "maximum_train_images": max_count,
    "median_train_images": float(train_counts.median()),
    "mean_train_images": float(train_counts.mean()),
    "imbalance_ratio_max_to_min": round(
        max_count / min_count, 2
    ) if min_count else None,
    "classes_below_50_train_images": int(
        (train_counts < 50).sum()
    ),
    "classes_below_100_train_images": int(
        (train_counts < 100).sum()
    ),
    "classes_above_1000_train_images": int(
        (train_counts > 1000).sum()
    ),
    "smallest_classes": [
        {
            "class_name": name,
            "train": int(row["train"]),
            "validation": int(row["validation"]),
            "test": int(row["test"]),
        }
        for name, row in report.head(10).iterrows()
    ],
    "largest_classes": [
        {
            "class_name": name,
            "train": int(row["train"]),
            "validation": int(row["validation"]),
            "test": int(row["test"]),
        }
        for name, row in report.sort_values(
            "train", ascending=False
        ).head(10).iterrows()
    ],
}


# --------------------------------------------------
# 4. SAVE SUMMARY
# --------------------------------------------------

with open(OUTPUT_JSON, "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4)


# --------------------------------------------------
# 5. DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 75)
print("CLASS IMBALANCE SUMMARY")
print("=" * 75)

print(json.dumps(summary, indent=4))

print("\n" + "=" * 75)
print("ALL 76 CLASSES — TRAINING DISTRIBUTION")
print("=" * 75)

print(
    report[
        ["class_id", "train", "validation", "test", "total"]
    ].to_string()
)

print("\nSaved:")
print(OUTPUT_CSV)
print(OUTPUT_JSON)
