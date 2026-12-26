import torch
from pathlib import Path

checkpoint_path = Path(
    "backups/training_backup/unified_resnet50_last.pth"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=False
)

print("\n--- CHECKPOINT KEYS ---")
for key, value in checkpoint.items():
    if isinstance(value, dict):
        print(f"{key}: dictionary with {len(value)} entries")
    elif isinstance(value, list):
        print(f"{key}: list with {len(value)} entries")
    else:
        print(f"{key}: {type(value).__name__} = {value}")

print("\n--- MODEL STATE DICT KEYS ---")

state = checkpoint["model_state_dict"]

for key in list(state.keys())[:8]:
    print(key, tuple(state[key].shape))

print("\n--- CHECKPOINT METADATA ---")
print("Epoch:", checkpoint.get("epoch"))
print("Number of classes:", checkpoint.get("num_classes"))
print("Class mapping entries:", len(checkpoint.get("class_to_idx", {})))
