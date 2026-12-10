
import pandas as pd

duplicate_path = "data/metadata/cross_dataset_duplicate_audit.csv"
mapping_path = "data/metadata/source_class_mapping.csv"

duplicates = pd.read_csv(duplicate_path)
mapping = pd.read_csv(mapping_path)

# Normalize split naming.
duplicates["split_normalized"] = (
    duplicates["split"].astype(str).str.strip().str.lower()
    .replace({"val": "validation"})
)

# Match original dataset labels to taxonomy entries.
merged = duplicates.merge(
    mapping,
    left_on=["dataset", "class_name"],
    right_on=["source_dataset", "source_class"],
    how="left",
    indicator=True
)

print("===== TAXONOMY JOIN AUDIT =====")
print("Total duplicate records:", len(merged))
print("Successfully mapped:", (merged["_merge"] == "both").sum())
print("Unmapped records:", (merged["_merge"] == "left_only").sum())

if (merged["_merge"] == "left_only").any():
    print("\nUnmapped examples:")
    print(
        merged.loc[
            merged["_merge"] == "left_only",
            ["dataset", "class_name"]
        ].drop_duplicates().head(30).to_string(index=False)
    )

# Group duplicate records using their image hash.
def unique_values(series):
    values = series.dropna().astype(str).unique()
    return " | ".join(sorted(values))

groups = merged.groupby("sha256").agg(
    records=("sha256", "size"),
    datasets=("dataset", "nunique"),
    splits=("split_normalized", "nunique"),
    original_labels=("class_name", unique_values),
    canonical_classes=("canonical_class", unique_values),
    mapping_statuses=("mapping_status", unique_values),
    eligible_values=("training_eligible", unique_values),
    dataset_names=("dataset", unique_values),
    split_names=("split_normalized", unique_values)
).reset_index()

# Count distinct canonical classes, ignoring missing mappings.
canonical_counts = (
    merged.groupby("sha256")["canonical_class"]
    .nunique()
    .rename("canonical_label_count")
)

groups = groups.merge(
    canonical_counts,
    on="sha256",
    how="left"
)

groups["has_canonical_conflict"] = (
    groups["canonical_label_count"] > 1
)

groups["cross_dataset"] = groups["datasets"] > 1
groups["cross_split"] = groups["splits"] > 1

# Identify groups where any record has a review-required mapping.
review_hashes = set(
    merged.loc[
        merged["mapping_status"] == "review_required",
        "sha256"
    ]
)

groups["contains_review_required"] = (
    groups["sha256"].isin(review_hashes)
)

# Identify groups with incomplete taxonomy mappings.
unmapped_hashes = set(
    merged.loc[
        merged["canonical_class"].isna(),
        "sha256"
    ]
)

groups["contains_unmapped_record"] = (
    groups["sha256"].isin(unmapped_hashes)
)

print("\n===== CANONICAL DUPLICATE SUMMARY =====")
print("Duplicate groups:", len(groups))
print("Cross-dataset groups:", groups["cross_dataset"].sum())
print("Cross-split groups:", groups["cross_split"].sum())
print(
    "Cross-dataset AND cross-split:",
    (groups["cross_dataset"] & groups["cross_split"]).sum()
)
print(
    "Groups with multiple canonical classes:",
    groups["has_canonical_conflict"].sum()
)
print(
    "Groups requiring mapping review:",
    groups["contains_review_required"].sum()
)
print(
    "Groups with unmapped records:",
    groups["contains_unmapped_record"].sum()
)

print("\n===== CANONICAL CONFLICT EXAMPLES =====")
conflicts = groups[groups["has_canonical_conflict"]]

print(
    conflicts[
        [
            "records",
            "dataset_names",
            "split_names",
            "original_labels",
            "canonical_classes",
            "mapping_statuses"
        ]
    ].head(40).to_string(index=False)
)

print("\n===== CROSS-SPLIT GROUPS =====")
leakage = groups[groups["cross_split"]]

print(
    leakage[
        [
            "records",
            "dataset_names",
            "split_names",
            "canonical_classes"
        ]
    ].head(30).to_string(index=False)
)

groups.to_csv(
    "data/metadata/canonical_duplicate_group_audit.csv",
    index=False
)

print(
    "\nSaved: data/metadata/canonical_duplicate_group_audit.csv"
)
