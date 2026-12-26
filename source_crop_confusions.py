import pandas as pd
from pathlib import Path

df = pd.read_csv("results/test_evaluation_epoch12/predictions.csv")

df["true_crop"] = df["true_class"].str.split("__").str[0]
df["predicted_crop"] = df["predicted_class"].str.split("__").str[0]

df = df[df["true_crop"] != df["predicted_crop"]]

output_dir = Path("results/test_evaluation_epoch12")

for source in ["PlantVillage", "PlantWild", "PlantDoc"]:
    subset = df[df["representative_dataset"] == source]

    pairs = (
        subset.groupby(["true_crop", "predicted_crop"])
        .size()
        .reset_index(name="errors")
        .sort_values("errors", ascending=False)
    )

    pairs.to_csv(
        output_dir / f"crop_confusions_{source.lower()}.csv",
        index=False
    )

    print(f"\n--- {source}: TOP 10 CROP CONFUSIONS ---")
    print(pairs.head(10).to_string(index=False))

print("\nReports saved successfully.")
