
import torch
import sys
from pathlib import Path

# Import our original CNN architecture
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ml.models.baseline_cnn import BaselineCNN

# Paths
CHECKPOINT_PATH = "ml/models/baseline_cnn_best.pth"

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load checkpoint
checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=True
)

# Initialize exact architecture
model = BaselineCNN(num_classes=38)

# Load trained weights
model.load_state_dict(checkpoint["model_state_dict"])

# Set inference mode
model.to(device)
model.eval()

print("Model loaded successfully!")
print("Device:", device)
print("Saved epoch:", checkpoint["epoch"])
print("Validation accuracy:", checkpoint["val_accuracy"])
print("Validation loss:", checkpoint["val_loss"])
print("Number of classes:", len(checkpoint["class_to_idx"]))

# Verify model parameters
total_parameters = sum(p.numel() for p in model.parameters())

print("Total parameters:", total_parameters)
