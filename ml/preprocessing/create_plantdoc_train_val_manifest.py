
import pandas as pd
from sklearn.model_selection import train_test_split

SOURCE = "data/metadata/plantdoc_manifest_experiment.csv"
OUTPUT = "data/metadata/plantdoc_manifest_train_val_test.csv"

VALIDATION_SIZE = 0.20
RANDOM_STATE = 42

df = pd.read_csv(SOURCE)

# Keep the original test set completely separate
train_df = df[df["split"] == "train"].copy()
test_df = df[df["split"] == "test"].copy()

# Verify that every class has enough training examples
class_counts = train_df["class_name"].value_counts()

if class_counts.min() < 2:
    raise ValueError(
        "At least one class has fewer than 2 training images. "
        "Inspect class counts before stratification."
    )

# Stratified train-validation split
train_part, val_part = train_test_split(
    train_df,
    test_size=VALIDATION_SIZE,
    random_state=RANDOM_STATE,
    stratify=train_df["class_name"]
)

train_part = train_part.copy()
val_part = val_part.copy()
test_df = test_df.copy()

train_part["split"] = "train"
val_part["split"] = "val"
test_df["split"] = "test"

# Combine and save
final_df = pd.concat(
    [train_part, val_part, test_df],
    ignore_index=True
)

final_df.to_csv(OUTPUT, index=False)

print("========== PLANTDOC FINAL SPLIT ==========")
print("Total images:", len(final_df))
print("\nSplit counts:")
print(final_df["split"].value_counts())

print("\nClass counts by split:")
print(
    final_df.groupby(["split", "class_name"])
    .size()
    .unstack(fill_value=0)
)

print("\nUnique classes:", final_df["class_name"].nunique())
print("\nSaved to:", OUTPUT)
