
import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50


class UnifiedResNet50(nn.Module):
    """
    ResNet50 transfer-learning model for PlantDiseaseAI.

    Input:
        Tensor of shape (batch_size, 3, 224, 224)

    Output:
        Raw class logits of shape (batch_size, num_classes).

    Do not apply softmax inside the model. CrossEntropyLoss
    expects raw logits.
    """

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        dropout: float = 0.3,
    ):
        super().__init__()

        if num_classes <= 1:
            raise ValueError("num_classes must be greater than 1.")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be between 0 and 1.")

        weights = (
            ResNet50_Weights.DEFAULT
            if pretrained
            else None
        )

        self.network = resnet50(weights=weights)

        # Replace the original 1000-class ImageNet output layer.
        input_features = self.network.fc.in_features

        self.network.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(input_features, num_classes),
        )

        self.num_classes = num_classes

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network(images)
