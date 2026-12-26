# PlantDiseaseAI - Development Progress

Last updated: 26 December 2026

## Completed

### Dataset and model
- Unified PlantVillage, PlantDoc and PlantWild datasets.
- Prepared a 76-class unified dataset.
- Trained ResNet50 using transfer learning.
- Completed head training and fine-tuning through epoch 12.
- Selected the epoch-12 checkpoint as the working model.
- Evaluated the model on the unified test set.

### Backend
- Created Python virtual environment in backend/.venv.
- Installed FastAPI, Uvicorn, Pillow, NumPy and PyTorch.
- Created backend/app/inference/predictor.py.
- Loaded the actual epoch-12 ResNet50 checkpoint.
- Verified the 76-class mapping.
- Created backend/app/main.py.
- Implemented GET /health.
- Implemented POST /api/v1/predict.
- Successfully tested real image predictions using Swagger.

### Frontend
- Created React application using Vite.
- Configured Tailwind CSS.
- Implemented farmer-facing landing page.
- Implemented image upload, preview, replacement and removal.
- Added JPG/PNG validation and 10 MB size limit.
- Connected React to the FastAPI prediction endpoint.
- Added prediction results and top-five predictions.
- Fixed prediction confidence display precision.

## Current architecture

Frontend:
React + Vite + Tailwind CSS

Backend:
FastAPI + PyTorch + Torchvision

Model:
ResNet50, 76 classes, epoch-12 checkpoint

API:
GET /health
POST /api/v1/predict

## Next development tasks

1. Create SQLite database using SQLAlchemy.
2. Design feedback database schema.
3. Implement farmer feedback submission API.
4. Connect feedback form to React.
5. Store uploaded images and prediction metadata.
6. Build feedback verification pipeline.
7. Develop admin/developer dashboard.
8. Implement verified-feedback dataset generation.
9. Develop controlled retraining and model evaluation pipeline.
10. Implement model versioning and safe model promotion.

## Important notes

- Do not overwrite the original model checkpoints.
- Do not commit datasets, model checkpoints, backups, .venv or node_modules to GitHub.
- Farmer feedback must not be treated as verified ground truth automatically.
- Retrained models must pass validation before deployment.
- Current model confidence scores are not calibrated probabilities.
