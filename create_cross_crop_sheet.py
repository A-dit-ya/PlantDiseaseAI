import pandas as pd
from PIL import Image, ImageDraw
from pathlib import Path
import textwrap

df = pd.read_csv("results/test_evaluation_epoch12/error_audit.csv")

def crop_name(label):
    return label.split("__")[0]

df["cross_crop"] = df.apply(
    lambda r: crop_name(r["TrueClass"]) != crop_name(r["PredictedClass"]),
    axis=1
)

df = df[
    (df["Source"] == "PlantWild") &
    (df["cross_crop"]) &
    (df["Confidence"] >= 0.90)
].sort_values("Confidence", ascending=False).head(6)

cell_w, cell_h = 600, 470
cols = 2
rows = (len(df) + cols - 1) // cols

sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), "white")
draw = ImageDraw.Draw(sheet)

for i, row in enumerate(df.itertuples(index=False)):
    x = (i % cols) * cell_w
    y = (i // cols) * cell_h

    try:
        image = Image.open(row.ImagePath).convert("RGB")
        image.thumbnail((cell_w - 20, 350))
        px = x + (cell_w - image.width) // 2
        sheet.paste(image, (px, y + 5))
    except Exception as e:
        draw.text((x + 10, y + 10), str(e), fill="red")

    draw.text((x + 10, y + 365), f"TRUE: {row.TrueClass}", fill="black")
    draw.text((x + 10, y + 395), f"PRED: {row.PredictedClass}", fill="red")
    draw.text((x + 10, y + 425), f"CONFIDENCE: {row.Confidence:.2%}", fill="blue")

output = Path("results/test_evaluation_epoch12/cross_crop_error_sheet.jpg")
sheet.save(output, quality=95)

print("Images selected:", len(df))
print("Saved:", output.resolve())
