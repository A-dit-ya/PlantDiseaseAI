import pandas as pd
from PIL import Image, ImageDraw
from pathlib import Path
import textwrap

df = pd.read_csv("results/test_evaluation_epoch12/error_audit.csv")

df["true_crop"] = df["TrueClass"].str.split("__").str[0]
df["pred_crop"] = df["PredictedClass"].str.split("__").str[0]

df = df[
    (df["Source"] == "PlantWild") &
    (df["true_crop"] != df["pred_crop"]) &
    (df["Confidence"].astype(float) >= 0.9999)
].sort_values("Confidence", ascending=False).head(6)

cell_w, cell_h = 700, 650
cols = 2
rows = (len(df) + cols - 1) // cols

sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), "white")
draw = ImageDraw.Draw(sheet)

for i, row in enumerate(df.itertuples(index=False)):
    x = (i % cols) * cell_w
    y = (i // cols) * cell_h

    img = Image.open(row.ImagePath).convert("RGB")
    img.thumbnail((cell_w - 30, 520))

    px = x + (cell_w - img.width) // 2
    sheet.paste(img, (px, y + 5))

    draw.text((x + 15, y + 535),
              "\n".join(textwrap.wrap("TRUE: " + row.TrueClass, 75)),
              fill="black")
    draw.text((x + 15, y + 575),
              "\n".join(textwrap.wrap("PRED: " + row.PredictedClass, 75)),
              fill="red")
    draw.text((x + 15, y + 615),
              f"Confidence: {float(row.Confidence):.4%}",
              fill="blue")

output = Path("results/test_evaluation_epoch12/high_confidence_cross_crop_errors.jpg")
sheet.save(output, quality=95)

print("Selected images:", len(df))
print("Saved:", output.resolve())
