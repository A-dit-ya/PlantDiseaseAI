
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]

CSV_PATH = ROOT / "results/test_evaluation/misclassified_images.csv"
OUTPUT_PATH = ROOT / "results/test_evaluation/top4_errors.png"

df = pd.read_csv(CSV_PATH)
top4 = df.nlargest(4, "confidence")

fig, axes = plt.subplots(2, 2, figsize=(14, 14))

for ax, (_, row) in zip(axes.flat, top4.iterrows()):

    image = Image.open(row["image_path"]).convert("RGB")

    ax.imshow(image)
    ax.axis("off")

    ax.set_title(
        f"ACTUAL:\n{row['true_label']}\n\n"
        f"PREDICTED:\n{row['predicted_label']}\n\n"
        f"CONFIDENCE: {row['confidence']:.2%}",
        fontsize=10,
        pad=12
    )

fig.suptitle(
    "Four Highest-Confidence Incorrect Predictions",
    fontsize=16
)

plt.tight_layout(rect=[0, 0, 1, 0.94])

plt.savefig(OUTPUT_PATH, dpi=180, bbox_inches="tight")
plt.show()

print("Saved:", OUTPUT_PATH)
