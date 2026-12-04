import pandas as pd

source = "data/metadata/plantdoc_manifest_clean.csv"
output = "data/metadata/plantdoc_manifest_experiment.csv"

excluded_class = "Tomato two spotted spider mites leaf"

df = pd.read_csv(source)

before = len(df)

experiment_df = df[
    df["class_name"] != excluded_class
].copy()

experiment_df.to_csv(output, index=False)

print("========== PLANTDOC EXPERIMENT DATASET ==========")
print("Original cleaned images:", before)
print("Excluded images:", before - len(experiment_df))
print("Remaining images:", len(experiment_df))
print("\nSplit counts:")
print(experiment_df["split"].value_counts())
print("\nNumber of classes:", experiment_df["class_name"].nunique())
print("\nExcluded class present:",
      excluded_class in experiment_df["class_name"].values)
print("\nSaved to:", output)
