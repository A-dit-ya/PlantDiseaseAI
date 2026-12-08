
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = (
    ROOT / "data/metadata/plantdoc_manifest_train_val_test.csv"
)

OUTPUT_PATH = (
    ROOT / "data/metadata/plantdoc_class_mapping.json"
)

df = pd.read_csv(MANIFEST_PATH)

# Generate deterministic alphabetical class mapping
class_names = sorted(df["class_name"].unique())

class_to_idx = {
    class_name: idx
    for idx, class_name in enumerate(class_names)
}

# Verify that all classes are represented in training
train_classes = set(
    df.loc[df["split"] == "train", "class_name"]
)

if train_classes != set(class_names):
    raise ValueError("Some classes are missing from training.")

# Save mapping
with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(class_to_idx, f, indent=4, ensure_ascii=False)

print("========== PLANTDOC CLASS MAPPING ==========")
print("Number of classes:", len(class_to_idx))

for name, idx in class_to_idx.items():
    print(f"{idx:2d}: {name}")

print("\nMapping saved to:")
print(OUTPUT_PATH)
