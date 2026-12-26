
import json
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError
from torchvision.models import resnet50
from torchvision import transforms


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[3]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "backups"
    / "training_backup"
    / "unified_resnet50_last.pth"
)

CLASS_MAPPING_PATH = (
    PROJECT_ROOT
    / "data"
    / "metadata"
    / "unified_class_mapping.json"
)


class UnifiedResNet50(nn.Module):
    """ResNet50 architecture matching the trained checkpoint."""

    def __init__(self, num_classes: int, dropout: float = 0.3):
        super().__init__()

        self.network = resnet50(weights=None)

        input_features = self.network.fc.in_features

        self.network.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(input_features, num_classes),
        )

    def forward(self, images):
        return self.network(images)


class PlantDiseasePredictor:

    def __init__(self):

        self.device = torch.device("cpu")

        if not CHECKPOINT_PATH.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {CHECKPOINT_PATH}"
            )

        if not CLASS_MAPPING_PATH.exists():
            raise FileNotFoundError(
                f"Class mapping not found: {CLASS_MAPPING_PATH}"
            )

        # Load class mapping
        with open(CLASS_MAPPING_PATH, "r", encoding="utf-8") as file:
            mapping = json.load(file)

        self.class_to_idx = mapping["class_to_idx"]

        self.idx_to_class = {
            int(index): class_name
            for class_name, index in self.class_to_idx.items()
        }

        self.num_classes = mapping["num_classes"]

        # Load trusted training checkpoint
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=self.device,
            weights_only=False,
        )

        if checkpoint["num_classes"] != self.num_classes:
            raise ValueError("Checkpoint and class mapping disagree.")

        if checkpoint["class_to_idx"] != self.class_to_idx:
            raise ValueError(
                "Checkpoint class mapping does not match JSON mapping."
            )

        # Reconstruct architecture
        self.model = UnifiedResNet50(
            num_classes=self.num_classes,
            dropout=0.3,
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )

        self.model.to(self.device)
        self.model.eval()

        self.model_version = "plantdiseaseai-resnet50-epoch12"

        # Evaluation preprocessing used during training
        self.transform = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        print("PlantDiseaseAI model loaded successfully.")
        print(f"Checkpoint epoch: {checkpoint['global_epoch']}")
        print(f"Number of classes: {self.num_classes}")

    def predict(self, image: Image.Image):

        if not isinstance(image, Image.Image):
            raise TypeError("Expected a PIL image.")

        image = image.convert("RGB")

        input_tensor = self.transform(image)
        input_tensor = input_tensor.unsqueeze(0).to(self.device)

        with torch.inference_mode():
            logits = self.model(input_tensor)

            probabilities = torch.softmax(logits, dim=1)

            top_probabilities, top_indices = torch.topk(
                probabilities,
                k=5,
                dim=1,
            )

        top_probabilities = top_probabilities[0].cpu().tolist()
        top_indices = top_indices[0].cpu().tolist()

        predicted_index = top_indices[0]
        predicted_class = self.idx_to_class[predicted_index]

        # Decode canonical class name.
        parts = predicted_class.split("__")

        crop = parts[0]
        disease_parts = parts[1:]

        # Remove dataset suffix from the disease label.
        if disease_parts and disease_parts[-1] in {
            "plantvillage",
            "plantdoc",
            "plantwild",
        }:
            disease_parts = disease_parts[:-1]

        disease = " ".join(disease_parts).replace("_", " ")

        top_predictions = []

        for probability, index in zip(
            top_probabilities,
            top_indices,
        ):
            label = self.idx_to_class[index]

            top_predictions.append({
                "class_name": label,
                "confidence": round(probability * 100, 4),
            })

        return {
            "predicted_class": predicted_class,
            "crop": crop.replace("_", " ").title(),
            "disease": disease.title(),
            "confidence": round(top_probabilities[0] * 100, 4),
            "top_predictions": top_predictions,
            "model_version": self.model_version,
        }


# Load model once when this module is imported.
predictor = PlantDiseasePredictor()
