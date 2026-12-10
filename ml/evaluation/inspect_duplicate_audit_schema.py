
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
METADATA = ROOT / "data" / "metadata"

files = [
    "cross_dataset_duplicate_audit.csv",
    "canonical_duplicate_group_audit.csv",
    "duplicate_training_eligibility_audit.csv",
    "duplicate_manual_review_records.csv",
]

for filename in files:
    path = METADATA / filename

    print("\n" + "=" * 80)
    print(filename)
    print("=" * 80)

    if not path.exists():
        print("NOT FOUND")
        continue

    df = pd.read_csv(path, nrows=3)

    print("Columns:", df.columns.tolist())
    print("\nSample:")
    print(df.to_string(index=False))
