
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
METADATA = ROOT / "data" / "metadata"

INPUT_FILE = METADATA / "unified_manifest_eligible.csv"

OUTPUT_LONG = METADATA / "unified_source_class_split_counts.csv"
OUTPUT_SUMMARY = METADATA / "unified_class_source_coverage.csv"
OUTPUT_JSON = METADATA / "unified_source_class_coverage_summary.json"

SPLITS = ["train", "validation", "test"]
DATASETS = ["PlantVillage", "PlantDoc", "PlantWild"]


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

df = pd.read_csv(INPUT_FILE)

required = {
    "sha256",
    "canonical_class",
    "split",
    "source_datasets",
}

if not required.issubset(df.columns):
    raise ValueError(
        f"Missing columns: {required - set(df.columns)}"
    )

print("Loaded eligible images:", len(df))


# --------------------------------------------------
# 2. EXPAND SOURCE DATASET NAMES
# --------------------------------------------------

expanded = df[
    ["sha256", "canonical_class", "split", "source_datasets"]
].copy()

expanded["source_dataset"] = (
    expanded["source_datasets"]
    .astype(str)
    .str.split(" | ", regex=False)
)

expanded = expanded.explode("source_dataset")

expanded["source_dataset"] = (
    expanded["source_dataset"].str.strip()
)

expanded = expanded[
    expanded["source_dataset"].isin(DATASETS)
].copy()

# A hash should be counted only once per originating dataset.
expanded = expanded.drop_duplicates(
    subset=["sha256", "canonical_class", "source_dataset"]
)


# --------------------------------------------------
# 3. CLASS x DATASET x SPLIT COUNTS
# --------------------------------------------------

long_counts = (
    expanded
    .groupby(["canonical_class", "source_dataset", "split"])
    .size()
    .reset_index(name="image_count")
)

pivot = (
    long_counts
    .pivot_table(
        index=["canonical_class", "source_dataset"],
        columns="split",
        values="image_count",
        fill_value=0,
        aggfunc="sum",
    )
    .reset_index()
)

for split in SPLITS:
    if split not in pivot.columns:
        pivot[split] = 0

pivot["total"] = pivot[SPLITS].sum(axis=1)

pivot = pivot[
    ["canonical_class", "source_dataset"] + SPLITS + ["total"]
]

pivot = pivot.sort_values(
    ["canonical_class", "source_dataset"]
)

pivot.to_csv(OUTPUT_LONG, index=False)


# --------------------------------------------------
# 4. PER-CLASS SOURCE SUMMARY
# --------------------------------------------------

class_rows = []

for class_name, group in expanded.groupby("canonical_class"):
    source_totals = (
        group.groupby("source_dataset")["sha256"].nunique()
    )

    source_names = sorted(source_totals.index.tolist())

    split_counts = (
        df[df["canonical_class"] == class_name]["split"]
        .value_counts()
    )

    class_rows.append({
        "canonical_class": class_name,
        "total_unique_images": int(
            df[df["canonical_class"] == class_name]["sha256"].nunique()
        ),
        "source_dataset_count": len(source_names),
        "source_datasets": " | ".join(source_names),
        "PlantVillage": int(source_totals.get("PlantVillage", 0)),
        "PlantDoc": int(source_totals.get("PlantDoc", 0)),
        "PlantWild": int(source_totals.get("PlantWild", 0)),
        "train": int(split_counts.get("train", 0)),
        "validation": int(split_counts.get("validation", 0)),
        "test": int(split_counts.get("test", 0)),
    })

summary = pd.DataFrame(class_rows)

summary = summary.sort_values(
    ["source_dataset_count", "total_unique_images"],
    ascending=[True, True]
)

summary.to_csv(OUTPUT_SUMMARY, index=False)


# --------------------------------------------------
# 5. SUMMARY STATISTICS
# --------------------------------------------------

statistics = {
    "eligible_classes": int(len(summary)),
    "classes_from_one_dataset": int(
        (summary["source_dataset_count"] == 1).sum()
    ),
    "classes_from_two_datasets": int(
        (summary["source_dataset_count"] == 2).sum()
    ),
    "classes_from_three_datasets": int(
        (summary["source_dataset_count"] == 3).sum()
    ),
    "classes_with_no_plantdoc_images": int(
        (summary["PlantDoc"] == 0).sum()
    ),
    "classes_with_no_plantwild_images": int(
        (summary["PlantWild"] == 0).sum()
    ),
    "classes_with_no_plantvillage_images": int(
        (summary["PlantVillage"] == 0).sum()
    ),
    "source_image_attributions": {
        dataset: int(summary[dataset].sum())
        for dataset in DATASETS
    },
}

with open(OUTPUT_JSON, "w", encoding="utf-8") as file:
    json.dump(statistics, file, indent=4)


# --------------------------------------------------
# 6. DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 75)
print("CLASS SOURCE COVERAGE SUMMARY")
print("=" * 75)

print(json.dumps(statistics, indent=4))

print("\nSmallest classes by total image count:")
print(
    summary[
        [
            "canonical_class",
            "total_unique_images",
            "source_dataset_count",
            "PlantVillage",
            "PlantDoc",
            "PlantWild",
            "train",
            "validation",
            "test",
        ]
    ]
    .sort_values("total_unique_images")
    .head(15)
    .to_string(index=False)
)

print("\nSaved:")
print(OUTPUT_LONG)
print(OUTPUT_SUMMARY)
print(OUTPUT_JSON)
