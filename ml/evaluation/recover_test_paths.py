
from pathlib import Path
import hashlib
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

IMAGE_ROOT = (
    PROJECT_ROOT / "data" / "raw" /
    "extracted" / "raw" / "color"
)

MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "metadata" /
    "test_manifest.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "metadata" /
    "test_manifest_local.csv"
)


def calculate_sha256(path):
    sha256 = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


print("Loading original test manifest...")
manifest = pd.read_csv(MANIFEST_PATH)

print("Original test images:", len(manifest))

# Build a lookup from image hash to local image path
print("\nScanning extracted color images...")

hash_to_path = {}

image_files = [
    p for p in IMAGE_ROOT.rglob("*")
    if p.is_file() and p.suffix.lower() in
    {".jpg", ".jpeg", ".png"}
]

print("Images found:", len(image_files))

for i, image_path in enumerate(image_files, start=1):

    image_hash = calculate_sha256(image_path)

    if image_hash in hash_to_path:
        print("WARNING: Duplicate SHA-256:", image_hash)

    else:
        hash_to_path[image_hash] = image_path

    if i % 5000 == 0:
        print(f"Hashed {i}/{len(image_files)} images")


# Match original test manifest against local images
print("\nMatching original test images...")

recovered_paths = []
missing_hashes = []
class_mismatches = []

for _, row in manifest.iterrows():

    expected_hash = str(row["sha256"]).strip().lower()
    expected_class = str(row["class_name"])

    local_path = hash_to_path.get(expected_hash)

    if local_path is None:
        missing_hashes.append(expected_hash)
        recovered_paths.append(None)
        continue

    actual_class = local_path.parent.name

    if actual_class != expected_class:
        class_mismatches.append({
            "hash": expected_hash,
            "expected": expected_class,
            "actual": actual_class
        })

    recovered_paths.append(str(local_path.resolve()))


manifest["local_image_path"] = recovered_paths

matched = manifest["local_image_path"].notna().sum()

print("\n========== VERIFICATION RESULTS ==========")
print("Original test images:", len(manifest))
print("Successfully matched:", matched)
print("Missing images:", len(missing_hashes))
print("Class mismatches:", len(class_mismatches))

# Save only if every image is matched and class labels agree
if matched == len(manifest) and not class_mismatches:

    manifest.to_csv(OUTPUT_PATH, index=False)

    print("\nSUCCESS!")
    print("Recovered test manifest saved to:")
    print(OUTPUT_PATH)

else:
    print("\nVERIFICATION FAILED.")
    print("No verified test manifest was saved.")

    if missing_hashes:
        print("First missing hashes:", missing_hashes[:10])

    if class_mismatches:
        print("First class mismatches:", class_mismatches[:10])
