
import pandas as pd

DUPLICATE_PATH = "data/metadata/cross_dataset_duplicate_audit.csv"
MAPPING_PATH = "data/metadata/source_class_mapping.csv"

OUTPUT_PATH = "data/metadata/duplicate_manual_review_records.csv"

# Load existing audit and taxonomy.
duplicates = pd.read_csv(DUPLICATE_PATH)
mapping = pd.read_csv(MAPPING_PATH)

# Normalize split names.
duplicates["split_normalized"] = (
    duplicates["split"]
    .astype(str)
    .str.strip()
    .str.lower()
    .replace({"val": "validation"})
)

# Join duplicate records with taxonomy.
df = duplicates.merge(
    mapping,
    left_on=["dataset", "class_name"],
    right_on=["source_dataset", "source_class"],
    how="left"
)

if df["canonical_class"].isna().any():
    raise ValueError("Some duplicate records have no canonical mapping.")

# Calculate group-level properties.
stats = df.groupby("sha256").agg(
    record_count=("sha256", "size"),
    canonical_class_count=("canonical_class", "nunique"),
    split_count=("split_normalized", "nunique"),
    contains_review_required=(
        "mapping_status",
        lambda x: (x == "review_required").any()
    ),
    contains_ineligible_record=(
        "training_eligible",
        lambda x: (~x.astype(bool)).any()
    )
).reset_index()

# Identify groups requiring investigation.
stats["canonical_conflict"] = (
    stats["canonical_class_count"] > 1
)

stats["cross_split"] = stats["split_count"] > 1

stats["needs_review"] = (
    stats["canonical_conflict"]
    | stats["cross_split"]
    | stats["contains_review_required"]
)

review_hashes = set(
    stats.loc[stats["needs_review"], "sha256"]
)

# Keep every source record belonging to a selected group.
review = df[df["sha256"].isin(review_hashes)].copy()

# Attach group-level audit information.
review = review.merge(
    stats,
    on="sha256",
    how="left"
)

# Arrange columns for manual inspection.
columns = [
    "sha256",
    "record_count",
    "dataset",
    "split",
    "class_name",
    "crop",
    "condition",
    "disease",
    "canonical_class",
    "mapping_status",
    "training_eligible",
    "canonical_conflict",
    "cross_split",
    "contains_review_required",
    "contains_ineligible_record",
    "mapping_note",
    "path"
]

review = review[columns].sort_values(
    ["sha256", "dataset", "split"]
)

review.to_csv(OUTPUT_PATH, index=False)

print("===== DUPLICATE MANUAL REVIEW EXPORT =====")
print("Total duplicate groups:", len(stats))
print("Groups requiring investigation:", stats["needs_review"].sum())
print("Groups with canonical conflicts:", stats["canonical_conflict"].sum())
print("Groups crossing splits:", stats["cross_split"].sum())
print(
    "Groups containing review-required mappings:",
    stats["contains_review_required"].sum()
)
print("Records exported:", len(review))

print("\n===== SAMPLE REVIEW RECORDS =====")
print(review.head(12).to_string(index=False))

print("\nSaved:", OUTPUT_PATH)
