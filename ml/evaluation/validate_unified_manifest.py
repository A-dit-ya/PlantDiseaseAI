
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
METADATA = ROOT / "data" / "metadata"

SOURCE_FILE = METADATA / "unified_source_records.csv"
CANDIDATE_FILE = METADATA / "unified_manifest_candidates.csv"
ELIGIBLE_FILE = METADATA / "unified_manifest_eligible.csv"
EXCLUDED_FILE = METADATA / "unified_manifest_excluded.csv"
INVALID_FILE = METADATA / "unified_manifest_invalid_records.csv"

CLASS_OUTPUT = METADATA / "unified_class_split_counts.csv"
SOURCE_OUTPUT = METADATA / "unified_source_split_coverage.csv"
SUMMARY_OUTPUT = METADATA / "unified_validation_summary.json"

SPLITS = ["train", "validation", "test"]


def require_file(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")


def check_relative_path(value):
    path = Path(str(value))

    if not path.is_absolute():
        path = ROOT / path

    return path.is_file()


def to_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


# ------------------------------------------------------------
# 1. LOAD GENERATED FILES
# ------------------------------------------------------------

for path in [
    SOURCE_FILE,
    CANDIDATE_FILE,
    ELIGIBLE_FILE,
    EXCLUDED_FILE,
    INVALID_FILE,
]:
    require_file(path)

source = pd.read_csv(SOURCE_FILE)
candidates = pd.read_csv(CANDIDATE_FILE)
eligible = pd.read_csv(ELIGIBLE_FILE)
excluded = pd.read_csv(EXCLUDED_FILE)
invalid = pd.read_csv(INVALID_FILE)

print("\nLoaded all unified manifest files.")

# ------------------------------------------------------------
# 2. CHECK RECORD COUNTS
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("RECORD COUNT CHECK")
print("=" * 70)

print("Source records:", len(source))
print("Unique hash groups:", len(candidates))
print("Eligible images:", len(eligible))
print("Excluded images:", len(excluded))
print("Invalid source records:", len(invalid))

assert len(candidates) == len(eligible) + len(excluded), (
    "Candidate count does not equal eligible + excluded."
)

assert len(source) == 75381, (
    f"Expected 75,381 source records; found {len(source)}."
)

# ------------------------------------------------------------
# 3. CHECK HASH UNIQUENESS
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("HASH UNIQUENESS CHECK")
print("=" * 70)

assert candidates["sha256"].is_unique, (
    "A SHA-256 appears more than once in candidate manifest."
)

assert eligible["sha256"].is_unique, (
    "A SHA-256 appears more than once in eligible manifest."
)

all_hashes = set(candidates["sha256"].dropna())
eligible_hashes = set(eligible["sha256"].dropna())
excluded_hashes = set(excluded["sha256"].dropna())

assert eligible_hashes.isdisjoint(excluded_hashes), (
    "A hash occurs in both eligible and excluded manifests."
)

assert eligible_hashes | excluded_hashes == all_hashes, (
    "Some candidate hashes are missing from eligible/excluded outputs."
)

print("PASS: Each candidate SHA-256 occurs exactly once.")
print("PASS: Eligible and excluded hashes do not overlap.")

# ------------------------------------------------------------
# 4. CHECK IMAGE FILE EXISTENCE
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("IMAGE PATH CHECK")
print("=" * 70)

missing_source = source[
    ~source["local_path"].map(check_relative_path)
]

missing_candidates = candidates[
    ~candidates["image_path"].map(check_relative_path)
]

print("Missing source image files:", len(missing_source))
print("Missing representative image files:", len(missing_candidates))

if len(missing_source):
    missing_source.to_csv(
        METADATA / "validation_missing_source_images.csv",
        index=False
    )

if len(missing_candidates):
    missing_candidates.to_csv(
        METADATA / "validation_missing_candidate_images.csv",
        index=False
    )

# ------------------------------------------------------------
# 5. CHECK ELIGIBILITY DECISIONS
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("ELIGIBILITY POLICY CHECK")
print("=" * 70)

eligible_candidates = candidates[
    candidates["decision"] == "eligible"
].copy()

assert len(eligible_candidates) == len(eligible), (
    "Eligible manifest count differs from candidate decisions."
)

for column in [
    "has_canonical_conflict",
    "has_unmapped",
    "has_review_required",
    "contains_ineligible_record",
]:
    flagged = eligible_candidates[column].map(to_bool).sum()
    print(f"{column}: {flagged}")

    assert flagged == 0, (
        f"Eligible manifest contains records flagged by {column}."
    )

print("PASS: No flagged candidate was included as eligible.")

# ------------------------------------------------------------
# 6. CHECK SPLIT VALIDITY
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("SPLIT CHECK")
print("=" * 70)

unexpected_splits = set(eligible["split"].dropna()) - set(SPLITS)

assert not unexpected_splits, (
    f"Unexpected split labels: {unexpected_splits}"
)

split_counts = eligible["split"].value_counts().reindex(
    SPLITS, fill_value=0
)

print(split_counts.to_string())

# ------------------------------------------------------------
# 7. CLASS COUNTS BY SPLIT
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("CLASS DISTRIBUTION CHECK")
print("=" * 70)

class_counts = (
    eligible
    .groupby(["canonical_class", "split"])
    .size()
    .unstack(fill_value=0)
    .reindex(columns=SPLITS, fill_value=0)
)

class_counts["total"] = class_counts[SPLITS].sum(axis=1)

class_counts = class_counts.sort_values(
    ["total", "canonical_class"],
    ascending=[True, True]
)

class_counts.to_csv(CLASS_OUTPUT)

print("Number of eligible classes:", len(class_counts))
print("Classes with no training images:", int(
    (class_counts["train"] == 0).sum()
))
print("Classes with no validation images:", int(
    (class_counts["validation"] == 0).sum()
))
print("Classes with no test images:", int(
    (class_counts["test"] == 0).sum()
))
print("Classes with fewer than 10 test images:", int(
    (class_counts["test"] < 10).sum()
))

print("\nSmallest 15 classes:")
print(class_counts.head(15).to_string())

# ------------------------------------------------------------
# 8. SOURCE DATASET COVERAGE BY SPLIT
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("SOURCE DATASET COVERAGE")
print("=" * 70)

coverage = eligible[
    ["sha256", "split", "source_datasets"]
].copy()

coverage["source_dataset"] = (
    coverage["source_datasets"]
    .astype(str)
    .str.split(" | ", regex=False)
)

coverage = coverage.explode("source_dataset")

coverage["source_dataset"] = (
    coverage["source_dataset"].str.strip()
)

coverage = coverage[
    coverage["source_dataset"].ne("")
]

source_counts = (
    coverage
    .groupby(["source_dataset", "split"])["sha256"]
    .nunique()
    .unstack(fill_value=0)
    .reindex(columns=SPLITS, fill_value=0)
)

source_counts["total"] = source_counts[SPLITS].sum(axis=1)

source_counts.to_csv(SOURCE_OUTPUT)

print(source_counts.to_string())

# ------------------------------------------------------------
# 9. FINAL AUDIT SUMMARY
# ------------------------------------------------------------

summary = {
    "source_records": int(len(source)),
    "unique_hash_groups": int(len(candidates)),
    "eligible_images": int(len(eligible)),
    "excluded_images": int(len(excluded)),
    "invalid_records": int(len(invalid)),
    "missing_source_files": int(len(missing_source)),
    "missing_candidate_files": int(len(missing_candidates)),
    "unique_eligible_hashes": bool(eligible["sha256"].is_unique),
    "unique_candidate_hashes": bool(candidates["sha256"].is_unique),
    "eligible_class_count": int(len(class_counts)),
    "classes_without_train": int(
        (class_counts["train"] == 0).sum()
    ),
    "classes_without_validation": int(
        (class_counts["validation"] == 0).sum()
    ),
    "classes_without_test": int(
        (class_counts["test"] == 0).sum()
    ),
    "classes_with_less_than_10_test_images": int(
        (class_counts["test"] < 10).sum()
    ),
    "split_counts": {
        str(k): int(v)
        for k, v in split_counts.items()
    },
    "all_checks_passed": (
        len(missing_source) == 0
        and len(missing_candidates) == 0
        and eligible["sha256"].is_unique
        and candidates["sha256"].is_unique
        and len(invalid) == 0
    ),
}

with open(SUMMARY_OUTPUT, "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4)

print("\n" + "=" * 70)
print("FINAL VALIDATION SUMMARY")
print("=" * 70)

print(json.dumps(summary, indent=4))

print("\nSaved:")
print(CLASS_OUTPUT)
print(SOURCE_OUTPUT)
print(SUMMARY_OUTPUT)
