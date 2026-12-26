import pandas as pd
from pathlib import Path

df = pd.read_csv("results/test_evaluation_epoch12/predictions.csv")

df["true_crop"] = df["true_class"].str.split("__").str[0]
df["predicted_crop"] = df["predicted_class"].str.split("__").str[0]

df["crop_correct"] = (
    df["true_crop"] == df["predicted_crop"]
)

# Evaluate each true crop separately within each source.
summary = (
    df.groupby(["representative_dataset", "true_crop"])
    .agg(
        images=("crop_correct", "size"),
        correct=("crop_correct", "sum")
    )
    .reset_index()
)

summary["errors"] = summary["images"] - summary["correct"]
summary["crop_accuracy"] = (
    summary["correct"] / summary["images"]
)

summary = summary.sort_values(
    ["representative_dataset", "crop_accuracy"]
)

output = Path("results/test_evaluation_epoch12/crop_accuracy_by_source.csv")
summary.to_csv(output, index=False)

plantwild = summary[
    (summary["representative_dataset"] == "PlantWild") &
    (summary["images"] >= 10)
].sort_values("crop_accuracy")

print("\n--- LOWEST PLANTWILD CROP ACCURACY ---")
print(
    plantwild.head(15).to_string(
        index=False,
        formatters={"crop_accuracy": "{:.2%}".format}
    )
)

print("\n--- HIGHEST PLANTWILD CROP ACCURACY ---")
print(
    plantwild.tail(10).sort_values(
        "crop_accuracy", ascending=False
    ).to_string(
        index=False,
        formatters={"crop_accuracy": "{:.2%}".format}
    )
)

print("\nSaved:", output.resolve())
