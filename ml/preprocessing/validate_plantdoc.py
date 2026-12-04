
from pathlib import Path
import hashlib
import pandas as pd
from PIL import Image

manifest_path = Path("data/metadata/plantdoc_manifest.csv")
df = pd.read_csv(manifest_path)

print("========== PLANTDOC VALIDATION ==========")
print("Total manifest rows:", len(df))

missing = []
corrupted = []
hash_records = []

for i, row in df.iterrows():
    path = Path(row["image_path"])

    if not path.exists():
        missing.append(str(path))
        continue

    try:
        with Image.open(path) as img:
            img.verify()

        # Calculate SHA-256 for duplicate detection
        digest = hashlib.sha256(path.read_bytes()).hexdigest()

        hash_records.append({
            "hash": digest,
            "split": row["split"],
            "class_name": row["class_name"],
            "image_path": str(path)
        })

    except Exception as e:
        corrupted.append({
            "path": str(path),
            "error": str(e)
        })

hash_df = pd.DataFrame(hash_records)

print("\nImages missing:", len(missing))
print("Corrupted images:", len(corrupted))
print("Successfully verified:", len(hash_records))

if not hash_df.empty:
    # Exact duplicate images
    duplicate_groups = hash_df[
        hash_df.duplicated("hash", keep=False)
    ].sort_values("hash")

    print("\nDuplicate image rows:", len(duplicate_groups))

    # Duplicates appearing in both train and test
    cross_split = (
        duplicate_groups.groupby("hash")["split"]
        .nunique()
    )

    cross_split_hashes = cross_split[cross_split > 1].index

    cross_split_duplicates = duplicate_groups[
        duplicate_groups["hash"].isin(cross_split_hashes)
    ]

    print("Cross-split duplicate groups:", len(cross_split_hashes))

    # Same image assigned different labels
    conflicting = (
        duplicate_groups.groupby("hash")["class_name"]
        .nunique()
    )

    conflicting_hashes = conflicting[conflicting > 1].index

    print("Different-label duplicate groups:", len(conflicting_hashes))

    duplicate_groups.to_csv(
        "data/metadata/plantdoc_duplicates.csv",
        index=False
    )

    cross_split_duplicates.to_csv(
        "data/metadata/plantdoc_cross_split_duplicates.csv",
        index=False
    )

print("\nValidation complete.")
