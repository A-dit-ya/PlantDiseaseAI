
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
METADATA = ROOT / "data" / "metadata"

INPUT = METADATA / "unified_class_source_coverage.csv"

OUTPUT = METADATA / "experiment_class_report.csv"

df = pd.read_csv(INPUT)

# Class groups
single = df[df["source_dataset_count"] == 1].copy()
two = df[df["source_dataset_count"] == 2].copy()
three = df[df["source_dataset_count"] == 3].copy()

print("\n" + "=" * 75)
print("SOURCE-SPECIFIC CLASSES")
print("=" * 75)

print("\nPlantVillage only:")
print(
    single[single["source_datasets"] == "PlantVillage"][
        "canonical_class"
    ].to_string(index=False)
)

print("\nPlantWild only:")
print(
    single[single["source_datasets"] == "PlantWild"][
        "canonical_class"
    ].to_string(index=False)
)

print("\nPlantVillage + PlantWild only:")
print(
    two["canonical_class"].to_string(index=False)
)

print("\n" + "=" * 75)
print("CLASSES SHARED ACROSS ALL THREE DATASETS")
print("=" * 75)

print(
    three[
        [
            "canonical_class",
            "PlantVillage",
            "PlantDoc",
            "PlantWild",
            "train",
            "validation",
            "test",
            "total_unique_images",
        ]
    ].to_string(index=False)
)

# Save a report with experiment category
df["experiment_group"] = df["source_dataset_count"].map({
    1: "single_source",
    2: "two_source",
    3: "three_source",
})

df.to_csv(OUTPUT, index=False)

print("\nClass counts:")
print("Single-source:", len(single))
print("Two-source:", len(two))
print("Three-source:", len(three))

print("\nSaved:", OUTPUT)
