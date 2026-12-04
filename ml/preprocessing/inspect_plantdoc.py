
from pathlib import Path
import pandas as pd

ROOT = Path("data/external/plantdoc_clean")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

records = []

for split in ["train", "test"]:
    split_dir = ROOT / split

    for class_dir in sorted(split_dir.iterdir()):
        if not class_dir.is_dir():
            continue

        for image_path in sorted(class_dir.rglob("*")):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                records.append({
                    "split": split,
                    "class_name": class_dir.name,
                    "image_path": str(image_path.resolve())
                })

df = pd.DataFrame(records)

output_dir = Path("data/metadata")
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "plantdoc_manifest.csv"
df.to_csv(output_path, index=False)

print("PlantDoc inventory completed")
print("Total images:", len(df))

print("\nImages per split:")
print(df.groupby("split").size())

print("\nImages per class:")
print(df.groupby(["split", "class_name"]).size())

print("\nManifest saved to:", output_path)
