
import pandas as pd

path = "data/metadata/plantdoc_duplicates.csv"
df = pd.read_csv(path)

print("========== CROSS-SPLIT DUPLICATES ==========")

cross = df.groupby("hash").filter(
    lambda group: group["split"].nunique() > 1
)

for i, (digest, group) in enumerate(
    cross.groupby("hash"), start=1
):
    print(f"\nCross-split group {i}")
    print(group[["split", "class_name", "image_path"]].to_string(index=False))

print("\n========== DIFFERENT-LABEL DUPLICATES ==========")

conflicts = df.groupby("hash").filter(
    lambda group: group["class_name"].nunique() > 1
)

for i, (digest, group) in enumerate(
    conflicts.groupby("hash"), start=1
):
    print(f"\nConflicting-label group {i}")
    print(group[["split", "class_name", "image_path"]].to_string(index=False))
