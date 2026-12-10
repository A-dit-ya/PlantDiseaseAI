
from pathlib import Path
from urllib.parse import unquote

import pandas as pd
from PIL import Image, ImageOps, ImageDraw, ImageFont


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CSV_PATH = (
    PROJECT_ROOT
    / "results/cross_dataset_evaluation/high_confidence_misclassified.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "results/cross_dataset_evaluation/"
    "pepper_bacterial_spot_contact_sheet.png"
)

TARGET_CLASS = "Pepper,_bell___Bacterial_spot"

NUM_IMAGES = 10

IMAGE_SIZE = (320, 250)
PANEL_WIDTH = 350
PANEL_HEIGHT = 370
COLUMNS = 2


# --------------------------------------------------
# 2. Load high-confidence errors
# --------------------------------------------------

print("Loading prediction records...")

df = pd.read_csv(CSV_PATH)

filtered = df[
    (df["predicted_plantvillage_class"] == TARGET_CLASS)
    & (df["correct"] == False)
].copy()

filtered["confidence"] = pd.to_numeric(
    filtered["confidence"],
    errors="coerce"
)

filtered = filtered.sort_values(
    "confidence",
    ascending=False
).head(NUM_IMAGES)

if filtered.empty:
    raise ValueError("No matching misclassified images found.")

print("Matching errors:", len(filtered))


# --------------------------------------------------
# 3. Resolve image paths
# --------------------------------------------------

def resolve_image_path(path_string):

    path = Path(str(path_string))

    if path.exists():
        return path

    # Try URL-decoding paths containing encoded spaces.
    decoded_path = Path(unquote(str(path)))

    if decoded_path.exists():
        return decoded_path

    return None


# --------------------------------------------------
# 4. Prepare contact sheet
# --------------------------------------------------

rows = (len(filtered) + COLUMNS - 1) // COLUMNS

sheet = Image.new(
    "RGB",
    (COLUMNS * PANEL_WIDTH, rows * PANEL_HEIGHT),
    "white"
)

draw = ImageDraw.Draw(sheet)

try:
    font = ImageFont.truetype("arial.ttf", 15)
    small_font = ImageFont.truetype("arial.ttf", 12)
except OSError:
    font = ImageFont.load_default()
    small_font = ImageFont.load_default()


# --------------------------------------------------
# 5. Add images and prediction information
# --------------------------------------------------

successful_images = 0
missing_images = []

for index, (_, record) in enumerate(filtered.iterrows()):

    image_path = resolve_image_path(record["image_path"])

    column = index % COLUMNS
    row = index // COLUMNS

    x = column * PANEL_WIDTH
    y = row * PANEL_HEIGHT

    if image_path is None:
        missing_images.append(str(record["image_path"]))
        draw.text(
            (x + 10, y + 20),
            "IMAGE NOT FOUND",
            fill="red",
            font=font
        )
        continue

    try:
        with Image.open(image_path) as img:
            image = img.convert("RGB")

        image.thumbnail(IMAGE_SIZE)

        image_panel = Image.new(
            "RGB",
            IMAGE_SIZE,
            "#eeeeee"
        )

        paste_x = (IMAGE_SIZE[0] - image.width) // 2
        paste_y = (IMAGE_SIZE[1] - image.height) // 2

        image_panel.paste(image, (paste_x, paste_y))

        sheet.paste(
            image_panel,
            (x + 15, y + 10)
        )

        successful_images += 1

        confidence = float(record["confidence"]) * 100

        true_class = str(record["plantdoc_class"])
        predicted_class = str(
            record["predicted_plantvillage_class"]
        )

        filename = image_path.name

        text_y = y + IMAGE_SIZE[1] + 20

        draw.text(
            (x + 15, text_y),
            f"Image {index + 1}: {filename[:38]}",
            fill="black",
            font=small_font
        )

        draw.text(
            (x + 15, text_y + 25),
            f"Actual: {true_class}",
            fill="black",
            font=font
        )

        draw.text(
            (x + 15, text_y + 55),
            f"Predicted: {predicted_class}",
            fill="red",
            font=small_font
        )

        draw.text(
            (x + 15, text_y + 80),
            f"Confidence: {confidence:.2f}%",
            fill="darkred",
            font=font
        )

        draw.line(
            (x + 10, y + PANEL_HEIGHT - 5,
             x + PANEL_WIDTH - 10, y + PANEL_HEIGHT - 5),
            fill="gray",
            width=1
        )

    except Exception as error:
        print(f"Could not open {image_path}: {error}")
        missing_images.append(str(image_path))


# --------------------------------------------------
# 6. Save contact sheet
# --------------------------------------------------

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

sheet.save(OUTPUT_PATH)

print("\nContact sheet generated successfully.")
print("Images included:", successful_images)
print("Images missing:", len(missing_images))
print("Saved to:", OUTPUT_PATH)

if missing_images:
    print("\nMissing image paths:")
    for path in missing_images:
        print(path)
