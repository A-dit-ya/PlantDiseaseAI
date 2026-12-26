import pandas as pd
from pathlib import Path
from sklearn.metrics import classification_report, accuracy_score

input_path = Path("results/test_evaluation_epoch12/predictions.csv")
output_dir = Path("results/test_evaluation_epoch12")
output_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(input_path)

# Extract crop names from the disease class labels.
df["true_crop"] = df["true_class"].str.split("__").str[0]
df["predicted_crop"] = df["predicted_class"].str.split("__").str[0]

# Crop-level correctness, independent of disease-level correctness.
df["crop_correct"] = df["true_crop"] == df["predicted_crop"]

def evaluate_crop_level(data, source_name):
    y_true = data["true_crop"]
    y_pred = data["predicted_crop"]

    report = classification_report(
        y_true,
        y_pred,
        output_dict=True,
        zero_division=0
    )

    result = {
        "source": source_name,
        "images": len(data),
        "crop_accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"]
    }

    return result, report

# Overall and source-wise metrics.
summary = []

for source in ["ALL", "PlantVillage", "PlantWild", "PlantDoc"]:
    subset = df if source == "ALL" else df[df["representative_dataset"] == source]

    if len(subset) == 0:
        continue

    result, report = evaluate_crop_level(subset, source)
    summary.append(result)

    pd.DataFrame(report).transpose().to_csv(
        output_dir / f"crop_classification_report_{source.lower()}.csv"
    )

summary_df = pd.DataFrame(summary)
summary_df.to_csv(output_dir / "crop_level_summary.csv", index=False)

# Disease is wrong, but crop is correct.
disease_wrong_crop_correct = df[
    (df["true_class"] != df["predicted_class"]) &
    (df["crop_correct"])
]

# Both disease and crop are wrong.
crop_wrong = df[~df["crop_correct"]]

# Crop confusion pairs.
confusion = (
    crop_wrong.groupby(["true_crop", "predicted_crop"])
    .size()
    .reset_index(name="count")
    .sort_values("count", ascending=False)
)

confusion.to_csv(output_dir / "crop_confusion_pairs.csv", index=False)

print("\n--- CROP-LEVEL SUMMARY ---")
print(summary_df.to_string(index=False))

print("\n--- DISEASE WRONG, CROP CORRECT ---")
print(len(disease_wrong_crop_correct))

print("\n--- CROP ALSO WRONG ---")
print(len(crop_wrong))

print("\n--- TOP 15 CROP CONFUSIONS ---")
print(confusion.head(15).to_string(index=False))

print("\nReports saved in:", output_dir.resolve())
