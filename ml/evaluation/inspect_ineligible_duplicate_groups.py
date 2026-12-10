
import pandas as pd

duplicates = pd.read_csv(
    "data/metadata/cross_dataset_duplicate_audit.csv"
)

mapping = pd.read_csv(
    "data/metadata/source_class_mapping.csv"
)

duplicates["split_normalized"] = (
    duplicates["split"]
    .astype(str)
    .str.strip()
    .str.lower()
    .replace({"val": "validation"})
)

df = duplicates.merge(
    mapping,
    left_on=["dataset", "class_name"],
    right_on=["source_dataset", "source_class"],
    how="left"
)

df["training_eligible"] = (
    df["training_eligible"]
    .astype(str)
    .str.lower()
    .map({"true": True, "false": False})
)

# Reproduce the clean-candidate criteria.
groups = df.groupby("sha256").agg(
    records=("sha256", "size"),
    canonical_classes=("canonical_class", "nunique"),
    splits=("split_normalized", "nunique"),
    has_review=("mapping_status",
                lambda x: (x == "review_required").any()),
    has_ineligible=("training_eligible",
                    lambda x: (~x).any())
).reset_index()

groups["conflict"] = groups["canonical_classes"] > 1
groups["cross_split"] = groups["splits"] > 1

clean_ineligible = groups[
    ~groups["conflict"]
    & ~groups["cross_split"]
    & ~groups["has_review"]
    & groups["has_ineligible"]
]

details = df[
    df["sha256"].isin(clean_ineligible["sha256"])
][[
    "sha256",
    "dataset",
    "split",
    "class_name",
    "canonical_class",
    "mapping_status",
    "training_eligible",
    "mapping_note",
    "path"
]].sort_values(["sha256", "dataset"])

print("===== 14 INELIGIBLE GROUPS: ORIGINAL RECORDS =====")
print(details.to_string(index=False))

details.to_csv(
    "data/metadata/ineligible_duplicate_group_details.csv",
    index=False
)

print("\nSaved: data/metadata/ineligible_duplicate_group_details.csv")
