
# PlantDiseaseAI — Project Status

Last updated: 4 December 2026

## 1. Project Objective

Develop an AI-based crop disease prediction and crop health monitoring system.

Initial phase: Multi-crop disease classification using PlantVillage.

Future phase: Real-world crop health monitoring.

## 2. Dataset

Dataset: PlantVillage

- Number of classes: 38
- Original image count: 54,305
- Cleaned image count: 54,284
- Training images: 37,998
- Validation images: 8,143
- Test images: 8,143

Dataset downloaded and extracted locally.

Original dataset ZIP verified successfully.
All 38 dataset folders match the saved class mapping.

## 3. Baseline CNN

Architecture: Custom BaselineCNN

- Four convolutional blocks
- Batch normalization
- ReLU activation
- Max pooling
- Adaptive average pooling
- Dropout
- 38-class classification head

Total parameters: 1,183,942

Training:
- Epochs: 15
- Best validation accuracy: 97.47%
- Best checkpoint: Epoch 11

## 4. Final Test Evaluation

Test images: 8,143

- Test accuracy: 97.09%
- Test loss: 0.097314
- Correct predictions: 7,906
- Incorrect predictions: 237
- Error rate: 2.91%

Macro F1-score: 0.96

Weighted F1-score: 0.97

## 5. Evaluation Artifacts

Location: results/test_evaluation/

- classification_report.csv
- confusion_matrix.csv
- test_metrics.json
- test_predictions.csv
- top_confusions_all.csv
- class_wise_recall.csv
- confusion_matrix_heatmap.png

## 6. Confusion Matrix Findings

Important classification confusions:

1. Corn grey leaf spot → Northern leaf blight: 18 errors
2. Tomato target spot → Spider mites: 17 errors
3. Pepper healthy → Cherry healthy: 13 errors
4. Tomato late blight → Potato late blight: 11 errors

Lowest recall:
- Potato healthy: 69.57%
- Corn grey leaf spot: 75.32%
- Apple cedar apple rust: 87.80%
- Pepper healthy: 87.84%

## 7. Current Project Status

Completed:
- Dataset preparation
- Dataset class mapping verification
- Baseline CNN implementation
- Baseline training
- Model checkpoint recovery and loading
- Test dataset path recovery
- Final test evaluation
- Classification report
- Confusion matrix analysis

## 8. Next Steps

1. Inspect the evaluation scripts.
2. Verify prediction-to-image path ordering.
3. Visualize misclassified test images.
4. Investigate major classification confusions.
5. Identify possible improvements.
6. Train improved model variants using training and validation data.
7. Evaluate the selected final model on the test dataset.

## 9. Important Experimental Rule

The test dataset has already been evaluated.

Do not use test results repeatedly to tune model hyperparameters.
Use training and validation data for model development.
Reserve the test dataset for final model evaluation.
