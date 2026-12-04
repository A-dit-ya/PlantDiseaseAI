
import zipfile
from pathlib import Path
import re

zip_path = Path(
    r"C:\Users\Lenovo\Downloads\PlantDoc-Dataset-master.zip"
)

output_dir = Path(
    r"D:\PlantDiseaseAI\PlantDiseaseAI\data\external\plantdoc_clean"
)

def safe_name(name):
    # Replace characters forbidden in Windows filenames
    name = re.sub(r'[<>:"/\\|?*]', "_", name)
    name = name.rstrip(" .")

    if not name:
        name = "unnamed"

    return name

if output_dir.exists() and any(output_dir.iterdir()):
    raise RuntimeError(
        "Destination is not empty. Stop and inspect it first."
    )

output_dir.mkdir(parents=True, exist_ok=True)

extracted = 0
renamed = 0


with zipfile.ZipFile(zip_path, "r") as z:
    for info in z.infolist():

        original_parts = Path(
            info.filename.replace("\\", "/")
        ).parts

        if not original_parts:
            continue

        safe_parts = [safe_name(part) for part in original_parts]

        # Remove the top-level archive folder
        if safe_parts and safe_parts[0] == "PlantDoc-Dataset-master":
            safe_parts = safe_parts[1:]

        if not safe_parts:
            continue

        # Shorten long filenames
        if len(safe_parts[-1]) > 100:
            filename = safe_parts[-1]
            suffix = Path(filename).suffix
            safe_parts[-1] = filename[:80] + suffix

        target = output_dir.joinpath(*safe_parts)

        # Prevent paths from escaping the destination
        if not target.resolve().is_relative_to(output_dir.resolve()):
            raise RuntimeError(f"Unsafe archive path: {info.filename}")

        if info.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue

        target.parent.mkdir(parents=True, exist_ok=True)

        # Avoid overwriting files with the same name
        if target.exists():
            stem = target.stem
            suffix = target.suffix
            counter = 1

            while target.exists():
                target = target.with_name(
                    f"{stem}_{counter}{suffix}"
                )
                counter += 1

        if target.name != original_parts[-1]:
            renamed += 1

        with z.open(info) as source, target.open("wb") as destination:
            destination.write(source.read())

        extracted += 1

print("Extraction completed!")
print("Files extracted:", extracted)
print("Filenames renamed:", renamed)
print("Destination:", output_dir)
