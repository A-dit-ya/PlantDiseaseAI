
from pathlib import Path
import json

import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# ============================================================
# 1. PROJECT PATHS
# ============================================================

import os

ROOT = Path(__file__).resolve().parents[2]

# Local project root by default.
# On Kaggle, this can point to the mounted input dataset.
DATA_ROOT = Path(
    os.environ.get("PLANTDISEASEAI_DATA_ROOT", str(ROOT))
)

METADATA = DATA_ROOT / "data" / "metadata"

MANIFEST_PATH = METADATA / "unified_manifest_eligible.csv"
MAPPING_PATH = METADATA / "unified_class_mapping.json"


# ============================================================
# 2. IMAGE CONFIGURATION
# ============================================================

IMAGE_SIZE = 224

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ============================================================
# 3. IMAGE TRANSFORMS
# ============================================================

def get_transforms():
    """
    Training images receive augmentation.
    Validation and test images receive deterministic transforms.
    """

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(
            IMAGE_SIZE,
            scale=(0.85, 1.0)
        ),

        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),

        transforms.RandomRotation(degrees=15),

        transforms.ColorJitter(
            brightness=0.10,
            contrast=0.10,
            saturation=0.10,
            hue=0.02
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        ),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        ),
    ])

    return train_transform, eval_transform


# ============================================================
# 4. UNIFIED PLANT DATASET
# ============================================================

class UnifiedPlantDataset(Dataset):

    def __init__(
        self,
        manifest_path=MANIFEST_PATH,
        mapping_path=MAPPING_PATH,
        split="train",
        transform=None,
        return_metadata=False,
    ):

        self.manifest_path = Path(manifest_path)
        self.mapping_path = Path(mapping_path)
        self.split = split
        self.transform = transform
        self.return_metadata = return_metadata

        if not self.manifest_path.exists():
            raise FileNotFoundError(self.manifest_path)

        if not self.mapping_path.exists():
            raise FileNotFoundError(self.mapping_path)

        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Invalid split: {split}")

        # Load the unified manifest.
        self.df = pd.read_csv(self.manifest_path)

        self.df = self.df[
            self.df["split"] == split
        ].reset_index(drop=True)

        if self.df.empty:
            raise ValueError(
                f"No images found for split: {split}"
            )

        # Load the fixed class mapping.
        with open(
            self.mapping_path,
            "r",
            encoding="utf-8"
        ) as file:
            mapping = json.load(file)

        self.class_to_idx = mapping["class_to_idx"]
        self.idx_to_class = {
            int(index): name
            for index, name in mapping["idx_to_class"].items()
        }

        self.num_classes = mapping["num_classes"]

        if len(self.class_to_idx) != self.num_classes:
            raise ValueError("Invalid class mapping.")

        # Convert class names into numerical labels.
        unknown_classes = (
            set(self.df["canonical_class"])
            - set(self.class_to_idx)
        )

        if unknown_classes:
            raise ValueError(
                f"Classes missing from mapping: {unknown_classes}"
            )

        self.df["label"] = self.df[
            "canonical_class"
        ].map(self.class_to_idx)

        self.df["label"] = self.df["label"].astype(int)

        # Resolve project-relative image paths.
        self.image_paths = [
    DATA_ROOT / Path(str(path))
    for path in self.df["image_path"]
]
        self.labels = self.df["label"].tolist()

        self.metadata = self.df[
            [
                "sha256",
                "canonical_class",
                "split",
                "representative_dataset",
                "representative_class_name",
                "source_datasets",
            ]
        ].copy()

        print(
            f"{split.capitalize()} dataset loaded: "
            f"{len(self.df)} images"
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        image_path = self.image_paths[index]
        label = self.labels[index]

        # Load image safely as RGB.
        with Image.open(image_path) as image:
            image = image.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        label = torch.tensor(
            label,
            dtype=torch.long
        )

        if self.return_metadata:
            metadata = self.metadata.iloc[index].to_dict()
            return image, label, metadata

        return image, label


# ============================================================
# 5. CREATE DATASETS AND DATALOADERS
# ============================================================

def create_unified_dataloaders(
    batch_size=32,
    num_workers=0,
):

    train_transform, eval_transform = get_transforms()

    train_dataset = UnifiedPlantDataset(
        split="train",
        transform=train_transform,
    )

    val_dataset = UnifiedPlantDataset(
        split="validation",
        transform=eval_transform,
    )

    test_dataset = UnifiedPlantDataset(
        split="test",
        transform=eval_transform,
    )

    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    return {
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "test_dataset": test_dataset,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "num_classes": train_dataset.num_classes,
        "class_to_idx": train_dataset.class_to_idx,
        "idx_to_class": train_dataset.idx_to_class,
    }


# ============================================================
# 6. DATALOADER SMOKE TEST
# ============================================================

if __name__ == "__main__":

    print("\nCreating unified DataLoaders...")

    loaders = create_unified_dataloaders(
        batch_size=16,
        num_workers=0,
    )

    print("\nDataset sizes:")
    print(
        "Train:",
        len(loaders["train_dataset"])
    )
    print(
        "Validation:",
        len(loaders["val_dataset"])
    )
    print(
        "Test:",
        len(loaders["test_dataset"])
    )

    print(
        "\nNumber of classes:",
        loaders["num_classes"]
    )

    # Test one batch from each loader.
    for split in ["train", "val", "test"]:

        images, labels = next(
            iter(loaders[f"{split}_loader"])
        )

        print(f"\n{split.upper()} BATCH")
        print("Image shape:", images.shape)
        print("Label shape:", labels.shape)
        print("Image dtype:", images.dtype)
        print("Label dtype:", labels.dtype)
        print(
            "Label range:",
            labels.min().item(),
            "to",
            labels.max().item()
        )

    print("\nAll DataLoader smoke tests completed.")
