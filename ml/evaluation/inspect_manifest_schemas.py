from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
METADATA = ROOT / "data" / "metadata"

files = [
    "train_manifest.csv",
    "val_manifest.csv",
    "test_manifest.csv",
    "test_manifest_local.csv",
    "plantdoc_manifest_train_val_test.csv",
    "source_class_mapping.csv",
]

for filename in files:
    path = METADATA / filename

    print("\n" + "=" * 80)
    print(f"FILE: {filename}")
    print("=" * 80)

    if not path.exists():
        print("NOT FOUND")
        continue

    df = pd.read_csv(path, nrows=3)

    print("Columns:", df.columns.tolist())
    print("\nFirst 3 records:")
    print(df.to_string(index=False))


# PlantWild files
plantwild = ROOT / "data" / "external" / "plantwild"

print("\n" + "=" * 80)
print("PLANTWILD FORMAT")
print("=" * 80)

for filename in ["classes.txt", "trainval.txt"]:
    path = plantwild / filename

    print(f"\nFILE: {filename}")

    if not path.exists():
        print("NOT FOUND")
        continue

    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i == 5:
                break
            print(line.rstrip())