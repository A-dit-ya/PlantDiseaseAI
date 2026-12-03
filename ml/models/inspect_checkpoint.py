
import torch

checkpoint_path = "ml/models/baseline_cnn_best.pth"

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True
)

print("Checkpoint type:", type(checkpoint))

if isinstance(checkpoint, dict):
    print("\nCheckpoint keys:")
    for key in checkpoint.keys():
        print("-", key)

    if all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
        print("\nFormat: Model state_dict")
    elif "model_state_dict" in checkpoint:
        print("\nFormat: Training checkpoint")
    else:
        print("\nFormat: Dictionary - needs further inspection")
