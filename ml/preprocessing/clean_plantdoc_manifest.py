
import pandas as pd

manifest_path = "data/metadata/plantdoc_manifest.csv"
duplicates_path = "data/metadata/plantdoc_duplicates.csv"

df = pd.read_csv(manifest_path)
duplicates = pd.read_csv(duplicates_path)

# Identify hashes assigned multiple labels
conflicting_hashes = set(
    duplicates.groupby("hash")["class_name"]
    .nunique()
    .loc[lambda x: x > 1]
    .index
)

# Identify hashes appearing in multiple splits
cross_split_hashes = set(
    duplicates.groupby("hash")["split"]
    .nunique()
    .loc[lambda x: x > 1]
    .index
)

# Build a hash lookup for every manifest row
import hashlib
from pathlib import Path

def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

df["hash"] = df["image_path"].apply(file_hash)

# Exclude every occurrence of a conflicting-label image
conflict_mask = df["hash"].isin(conflicting_hashes)

# For matching-label cross-split duplicates, retain test only
same_label_cross_split = (
    cross_split_hashes - conflicting_hashes
)

remove_train_duplicate = (
    df["hash"].isin(same_label_cross_split)
    & (df["split"] == "train")
)

excluded = df[conflict_mask | remove_train_duplicate].copy()
cleaned = df[~(conflict_mask | remove_train_duplicate)].copy()

# Save separate audit and cleaned manifests
cleaned.drop(columns=["hash"]).to_csv(
    "data/metadata/plantdoc_manifest_clean.csv",
    index=False
)

excluded.to_csv(
    "data/metadata/plantdoc_excluded_audit.csv",
    index=False
)

print("========== CLEANING SUMMARY ==========")
print("Original images:", len(df))
print("Conflicting-label images excluded:", conflict_mask.sum())
print("Matching-label training duplicates removed:",
      remove_train_duplicate.sum())
print("Remaining images:", len(cleaned))

print("\nRemaining split counts:")
print(cleaned["split"].value_counts())

print("\nRemaining classes:", cleaned["class_name"].nunique())
