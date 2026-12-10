# PlantVillage Baseline CNN — Experiment Record

## 1. Dataset

- Dataset: PlantVillage Color
- Number of classes: 38
- Images after exact SHA-256 deduplication: 54,284
- Training images: 37,998
- Validation images: 8,143
- Test images: 8,143
- Split: Stratified 70:15:15
- Split random state: 42

## 2. Model Architecture

Model: BaselineCNN

Four convolutional blocks:

- Block 1: 3 -> 32 channels
- Block 2: 32 -> 64 channels
- Block 3: 64 -> 128 channels
- Block 4: 128 -> 256 channels

Each block contains:
- Two Conv2d layers
- BatchNorm2d
- ReLU
- MaxPool2d

Classification head:
- AdaptiveAvgPool2d((1, 1))
- Flatten
- Dropout(0.3)
- Linear(256, 38)

## 3. Training Transformations

- RandomResizedCrop(224, scale=(0.85, 1.0))
- RandomHorizontalFlip(p=0.5)
- RandomVerticalFlip(p=0.5)
- RandomRotation(15)
- ColorJitter:
  - Brightness: 0.10
  - Contrast: 0.10
  - Saturation: 0.10
  - Hue: 0.02
- ToTensor()
- ImageNet normalization:
  - Mean: [0.485, 0.456, 0.406]
  - Standard deviation: [0.229, 0.224, 0.225]

## 4. Validation and Test Transformations

- Resize((224, 224))
- ToTensor()
- ImageNet normalization

## 5. DataLoader Configuration

- Batch size: 32
- Number of workers: 2
- Pin memory: True
- Training shuffle: True
- Validation shuffle: False
- Test shuffle: False

## 6. Training Hyperparameters

- Epochs: 15
- Optimizer: Adam
- Learning rate: 0.001
- Weight decay: 0.0001
- Loss function: CrossEntropyLoss

A ReduceLROnPlateau scheduler was configured with:
- Mode: max
- Factor: 0.5
- Patience: 3
- Minimum learning rate: 0.000001

However, scheduler.step() was not called in the recorded training loop.
Therefore, the scheduler did not modify the learning rate during this run.

## 7. Checkpoint Selection

The best checkpoint was selected using validation accuracy.

Checkpoint:
- Epoch: 11
- Validation accuracy: 97.47%
- Validation loss: approximately 0.087276

Checkpoint contents:
- epoch
- model_state_dict
- optimizer_state_dict
- val_accuracy
- val_loss
- class_to_idx

## 8. Final PlantVillage Test Results

- Test images: 8,143
- Test accuracy: 97.09%
- Correct predictions: 7,906
- Incorrect predictions: 237
- Macro F1: approximately 0.96
- Weighted F1: approximately 0.97

## 9. Reproducibility Notes

- Class indices were generated from sorted class names.
- Stratified splitting used random_state=42.
- No explicit global Python, NumPy or PyTorch random seed was found in the notebook.
- The test split was kept separate from model training and checkpoint selection.

## 10. Model Preservation

The original checkpoint is:

ml/models/baseline_cnn_best.pth

This checkpoint must remain unchanged.

All future fine-tuned models must use separate checkpoint filenames.
