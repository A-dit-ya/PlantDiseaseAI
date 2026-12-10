
import pandas as pd

DUPLICATE_PATH = "data/metadata/cross_dataset_duplicate_audit.csv"
MAPPING_PATH = "data/metadata/source_class_mapping.csv"

duplicates = pd.read_csv(DUPLICATE_PATH)
mapping = pd.read_csv(MAPPING_PATH)

# Normalize validation split names.
duplicates["split_normalized"] = (
    duplicates["split"]
    .astype(str)
    .str.strip()
    .str.lower()
    .replace({"val": "validation"})
)

# Join original image labels with taxonomy.
df = duplicates.merge(
    mapping,
    left_on=["dataset", "class_name"],
    right_on=["source_dataset", "source_class"],
    how="left"
)

if df["canonical_class"].isna().any():
    raise ValueError("Some records have missing taxonomy mappings.")

# Convert eligibility to proper boolean values.
df["training_eligible"] = (
    df["training_eligible"]
    .astype(str)
    .str.lower()
    .map({"true": True, "false": False})
)

if df["training_eligible"].isna().any():
    raise ValueError("Invalid training_eligible values found.")

# Calculate properties for each duplicate group.
groups = df.groupby("sha256").agg(
    records=("sha256", "size"),
    datasets=("dataset", "nunique"),
    splits=("split_normalized", "nunique"),
    canonical_classes=("canonical_class", "nunique"),
    has_review_required=(
        "mapping_status",
        lambda x: (x == "review_required").any()
    ),
    has_unmapped=(
        "canonical_class",
        lambda x: x.isna().any()
    ),
    contains_ineligible_record=(
        "training_eligible",
        lambda x: (~x).any()
    )
).reset_index()

# Identify other issues.
groups["has_canonical_conflict"] = (
    groups["canonical_classes"] > 1
)

groups["cross_split"] = groups["splits"] > 1

# Identify groups with no conflict, leakage, review or unmapped records.
clean_candidate = groups[
    ~groups["has_canonical_conflict"]
    & ~groups["cross_split"]
    & ~groups["has_review_required"]
    & ~groups["has_unmapped"]
]

ineligible_clean = clean_candidate[
    clean_candidate["contains_ineligible_record"]
]

eligible_clean = clean_candidate[
    ~clean_candidate["contains_ineligible_record"]
]

print("===== INDEPENDENT ISSUE COUNTS =====")
print("Total duplicate groups:", len(groups))
print("Canonical conflicts:",
      groups["has_canonical_conflict"].sum())
print("Cross-split groups:", groups["cross_split"].sum())
print("Review-required groups:", groups["has_review_required"].sum())
print("Unmapped groups:", groups["has_unmapped"].sum())
print("Groups containing ineligible records:",
      groups["contains_ineligible_record"].sum())

print("\n===== PREVIOUSLY UNFLAGGED GROUPS =====")
print("Total:", len(clean_candidate))
print("Training-ineligible:", len(ineligible_clean))
print("Training-eligible:", len(eligible_clean))

print("\n===== INELIGIBLE GROUP EXAMPLES =====")

if len(ineligible_clean):
    print(
        ineligible_clean[
            [
                "sha256",
                "records",
                "canonical_classes",
                "contains_ineligible_record"
            ]
        ].head(30).to_string(index=False)
    )
else:
    print("No ineligible groups found.")

groups.to_csv(
    "data/metadata/duplicate_training_eligibility_audit.csv",
    index=False
)

print("\nSaved:")
print("data/metadata/duplicate_training_eligibility_audit.csv")
