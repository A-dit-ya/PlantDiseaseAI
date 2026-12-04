
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CSV_PATH = (
    PROJECT_ROOT / "results/test_evaluation/misclassified_images.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "results/test_evaluation/high_confidence_misclassified_v2.png"
)

df = pd.read_csv(CSV_PATH)

top_images = df.nlargest(16, "confidence")

fig, axes = plt.subplots(4, 4, figsize=(22, 25))

for i, (_, row) in enumerate(top_images.iterrows()):

    ax = axes.flat[i]

    image = Image.open(row["image_path"]).convert("RGB")

    ax.imshow(image)
    ax.axis("off")

    true_label = row["true_label"].replace("___", " | ")
    predicted_label = row["predicted_label"].replace("___", " | ")

    confidence = row["confidence"] * 100

    title = (
        f"Actual: {true_label}\n"
        f"Predicted: {predicted_label}\n"
        f"Confidence: {confidence:.2f}%"
    )

    ax.set_title(title, fontsize=7, pad=8)

fig.suptitle(
    "Top 16 High-Confidence Misclassified Images",
    fontsize=16,
    y=0.995
)

plt.subplots_adjust(
    top=0.96,
    bottom=0.02,
    hspace=0.55,
    wspace=0.15
)

plt.savefig(
    OUTPUT_PATH,
    dpi=180,
    bbox_inches="tight"
)

plt.show()

print("Saved:", OUTPUT_PATH)
