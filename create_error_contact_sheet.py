import pandas as pd
from PIL import Image, ImageDraw
from pathlib import Path
import textwrap

audit_path = Path("results/test_evaluation_epoch12/error_audit.csv")
output_path = Path("results/test_evaluation_epoch12/plantwild_error_contact_sheet.jpg")

df = pd.read_csv(audit_path)
df = df[df["Source"] == "PlantWild"].head(20)

thumb_w, thumb_h = 260, 220
label_h = 100
cols = 4
rows = (len(df) + cols - 1) // cols

sheet = Image.new(
    "RGB",
    (cols * thumb_w, rows * (thumb_h + label_h)),
    "white"
)
draw = ImageDraw.Draw(sheet)

for i, row in enumerate(df.itertuples(index=False)):
    path = Path(row.ImagePath)
    x = (i % cols) * thumb_w
    y = (i // cols) * (thumb_h + label_h)

    try:
        img = Image.open(path).convert("RGB")
        img.thumbnail((thumb_w - 10, thumb_h - 10))
        px = x + (thumb_w - img.width) // 2
        py = y + (thumb_h - img.height) // 2
        sheet.paste(img, (px, py))
    except Exception as e:
        draw.text((x + 10, y + 10), f"Could not load image: {e}", fill="red")

    true_text = "\n".join(textwrap.wrap(f"True: {row.TrueClass}", 34))
    pred_text = "\n".join(textwrap.wrap(f"Pred: {row.PredictedClass}", 34))

    draw.text((x + 5, y + thumb_h), true_text, fill="black")
    draw.text((x + 5, y + thumb_h + 42), pred_text, fill="red")
    draw.text(
        (x + 5, y + thumb_h + 76),
        f"Confidence: {row.Confidence:.2%}",
        fill="blue"
    )

sheet.save(output_path, quality=90)
print(f"Saved contact sheet: {output_path.resolve()}")
print(f"Images included: {len(df)}")
