
import json
import torch

# File paths
mapping_path = "data/metadata/class_mapping.json"
checkpoint_path = "ml/models/baseline_cnn_best.pth"

# Load JSON mapping
with open(mapping_path, "r") as f:
    json_mapping = json.load(f)

# Load checkpoint
checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True
)

checkpoint_mapping = checkpoint["class_to_idx"]

print("JSON mapping classes:", len(json_mapping))
print("Checkpoint mapping classes:", len(checkpoint_mapping))

# Compare mappings
if json_mapping == checkpoint_mapping:
    print("\nSUCCESS: Both mappings are identical!")
else:
    print("\nWARNING: Mapping mismatch detected!")

    for class_name in sorted(set(json_mapping) | set(checkpoint_mapping)):
        if json_mapping.get(class_name) != checkpoint_mapping.get(class_name):
            print(
                class_name,
                "JSON:", json_mapping.get(class_name),
                "Checkpoint:", checkpoint_mapping.get(class_name)
            )
