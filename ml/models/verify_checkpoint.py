import torch
import json

checkpoint_path = "ml/models/baseline_cnn_best.pth"
mapping_path = "data/metadata/class_mapping.json"

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True
)

with open(mapping_path, "r", encoding="utf-8") as f:
    saved_mapping = json.load(f)

checkpoint_mapping = checkpoint["class_to_idx"]

print("Checkpoint epoch:", checkpoint["epoch"])
print("Validation accuracy:", checkpoint["val_accuracy"])
print("Validation loss:", checkpoint["val_loss"])

print("\nNumber of checkpoint classes:", len(checkpoint_mapping))
print("Number of saved mapping classes:", len(saved_mapping))

print("\nMappings identical:", checkpoint_mapping == saved_mapping)

if checkpoint_mapping != saved_mapping:
    print("\nCheckpoint mapping:")
    print(checkpoint_mapping)

    print("\nSaved mapping:")
    print(saved_mapping)