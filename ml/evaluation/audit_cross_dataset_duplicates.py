
import csv
import hashlib
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parents[2]

PV_ROOT = ROOT / "data/raw/extracted/raw/color"
PD_ROOT = ROOT / "data/external/plantdoc_clean"
PW_ROOT = ROOT / "data/external/plantwild"

METADATA = ROOT / "data/metadata"

OUTPUT = METADATA / "cross_dataset_duplicate_audit.csv"


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


records = []
missing = []
invalid = []


def add_record(dataset, split, class_name, path):
    path = Path(path)

    if not path.is_file():
        missing.append(str(path))
        return

    try:
        digest = sha256_file(path)
    except Exception as exc:
        invalid.append((str(path), str(exc)))
        return

    records.append({
        "dataset": dataset,
        "split": split,
        "class_name": class_name,
        "path": str(path.resolve()),
        "sha256": digest
    })


# --------------------------------------------------
# 1. PlantVillage
# --------------------------------------------------

print("\n===== PLANTVILLAGE =====")

pv_files = [
    ("train_manifest.csv", "train"),
    ("val_manifest.csv", "validation"),
    ("test_manifest_local.csv", "test")
]

for filename, split in pv_files:

    rows = read_csv(METADATA / filename)

    for row in rows:

        local_path = row.get("local_image_path", "").strip()

        if local_path:
            path = Path(local_path)
        else:
            # Convert Kaggle path into the local dataset path.
            marker = "/color/"

            if marker not in row["image_path"]:
                missing.append(row["image_path"])
                continue

            relative = row["image_path"].split(marker, 1)[1]
            relative = relative.replace("/", "\\")

            path = PV_ROOT / relative

        add_record(
            "PlantVillage",
            split,
            row["class_name"],
            path
        )

print("PlantVillage records processed.")


# --------------------------------------------------
# 2. PlantDoc
# --------------------------------------------------

print("\n===== PLANTDOC =====")

pd_rows = read_csv(
    METADATA / "plantdoc_manifest_train_val_test.csv"
)

for row in pd_rows:

    add_record(
        "PlantDoc",
        row["split"].strip().lower(),
        row["class_name"],
        Path(row["image_path"])
    )

print("PlantDoc records processed.")


# --------------------------------------------------
# 3. PlantWild
# --------------------------------------------------

print("\n===== PLANTWILD =====")

classes = {}

with (PW_ROOT / "classes.txt").open(
    "r", encoding="utf-8-sig"
) as file:

    for line in file:

        line = line.strip()

        if not line:
            continue

        class_id, class_name = line.split(maxsplit=1)
        classes[int(class_id)] = class_name.strip()


split_codes = {
    "0": "test",
    "1": "train",
    "2": "validation"
}

with (PW_ROOT / "trainval.txt").open(
    "r", encoding="utf-8-sig"
) as file:

    for line in file:

        line = line.strip()

        if not line:
            continue

        parts = line.split("=")

        if len(parts) != 3:
            invalid.append((line, "Malformed split entry"))
            continue

        relative_path, class_id, split_code = parts

        if int(class_id) not in classes:
            invalid.append((line, "Unknown class ID"))
            continue

        if split_code not in split_codes:
            invalid.append((line, "Unknown split code"))
            continue

        path = PW_ROOT / "images" / Path(relative_path)

        add_record(
            "PlantWild",
            split_codes[split_code],
            classes[int(class_id)],
            path
        )

print("PlantWild records processed.")


# --------------------------------------------------
# 4. Duplicate analysis
# --------------------------------------------------

print("\n===== AUDIT SUMMARY =====")

print("Total valid image records:", len(records))
print("Missing image paths:", len(missing))
print("Invalid entries:", len(invalid))

dataset_counts = Counter(r["dataset"] for r in records)

print("\nRecords by dataset:")

for dataset, count in sorted(dataset_counts.items()):
    print(f"{dataset}: {count}")


hash_groups = defaultdict(list)

for record in records:
    hash_groups[record["sha256"]].append(record)


duplicate_groups = [
    group for group in hash_groups.values()
    if len(group) > 1
]

cross_dataset_groups = [
    group for group in duplicate_groups
    if len({r["dataset"] for r in group}) > 1
]

cross_split_groups = [
    group for group in duplicate_groups
    if len({r["split"] for r in group}) > 1
]

cross_dataset_split_groups = [
    group for group in duplicate_groups
    if (
        len({r["dataset"] for r in group}) > 1
        and len({r["split"] for r in group}) > 1
    )
]

conflicting_label_groups = [
    group for group in duplicate_groups
    if len({r["class_name"] for r in group}) > 1
]

print("\nDuplicate groups:", len(duplicate_groups))
print("Cross-dataset duplicate groups:", len(cross_dataset_groups))
print("Cross-split duplicate groups:", len(cross_split_groups))
print(
    "Cross-dataset AND cross-split groups:",
    len(cross_dataset_split_groups)
)
print("Conflicting-label duplicate groups:", len(conflicting_label_groups))


# --------------------------------------------------
# 5. Save detailed audit
# --------------------------------------------------

fields = [
    "sha256",
    "dataset",
    "split",
    "class_name",
    "path"
]

with OUTPUT.open(
    "w", encoding="utf-8", newline=""
) as file:

    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()

    for group in duplicate_groups:

        for record in group:
            writer.writerow(record)


print("\nDetailed duplicate report:", OUTPUT)


# --------------------------------------------------
# 6. Show cross-dataset examples
# --------------------------------------------------

print("\n===== CROSS-DATASET EXAMPLES =====")

for group in cross_dataset_groups[:10]:

    print("\nDuplicate SHA256:", group[0]["sha256"])

    for record in group:

        print(
            record["dataset"],
            "|",
            record["split"],
            "|",
            record["class_name"],
            "|",
            record["path"]
        )


print("\n===== AUDIT COMPLETE =====")
