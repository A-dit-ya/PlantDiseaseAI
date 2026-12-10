
import pandas as pd

path = "data/metadata/canonical_duplicate_group_audit.csv"
df = pd.read_csv(path)

# Create mutually exclusive issue categories.
def classify(row):
    conflict = bool(row["has_canonical_conflict"])
    leakage = bool(row["cross_split"])
    review = bool(row["contains_review_required"])
    unmapped = bool(row["contains_unmapped_record"])

    if unmapped:
        return "Unmapped record"

    if conflict and leakage:
        return "Label conflict + split leakage"

    if conflict:
        return "Label conflict only"

    if leakage:
        return "Split leakage only"

    if review:
        return "Review-required mapping only"

    return "No flagged issue"


df["issue_category"] = df.apply(classify, axis=1)

summary = (
    df.groupby("issue_category")
    .agg(
        duplicate_groups=("sha256", "size"),
        image_records=("records", "sum")
    )
    .reset_index()
    .sort_values("duplicate_groups", ascending=False)
)

print("===== MUTUALLY EXCLUSIVE ISSUE SUMMARY =====")
print(summary.to_string(index=False))

print("\n===== SPLIT LEAKAGE DETAILS =====")
print(
    df.loc[
        df["cross_split"],
        [
            "sha256",
            "records",
            "dataset_names",
            "split_names",
            "canonical_classes",
            "has_canonical_conflict"
        ]
    ].to_string(index=False)
)

summary.to_csv(
    "data/metadata/duplicate_issue_combination_summary.csv",
    index=False
)

print("\nSaved:")
print("data/metadata/duplicate_issue_combination_summary.csv")
