# PlantDiseaseAI 🌱

**An AI-powered plant disease detection platform designed to help farmers identify crop diseases through image-based analysis.**

PlantDiseaseAI is a multi-crop plant disease detection project that uses deep learning and computer vision to classify plant leaf images. The project combines images from multiple datasets into a unified dataset and uses transfer learning with ResNet50 to recognize plant diseases.

The long-term goal is to develop a feedback-driven system that can automatically verify farmer feedback, improve its predictions through controlled retraining, and provide an accessible web application for farmers.

## 🚀 Current Features

- Multi-dataset integration using PlantVillage, PlantDoc, and PlantWild.
- Unified dataset preparation across multiple crops and disease categories.
- Image preprocessing and dataset organization.
- Transfer learning using pretrained ResNet50.
- Classification of 76 canonical classes.
- Model inference through a FastAPI backend.
- React-based web interface for image uploads.
- Prediction results with confidence scores and top-five predictions.

## 🗂️ Dataset

The project uses three publicly available plant disease image datasets:

- **PlantVillage:** Images of plant leaves under relatively controlled conditions.
- **PlantDoc:** Images collected in more varied and realistic environments.
- **PlantWild:** Images representing diverse real-world plant conditions.

These datasets were integrated into a unified dataset to support multi-crop disease classification.

### Dataset preparation

- Dataset integration and class mapping.
- Image validation and preprocessing.
- Duplicate and invalid-record analysis.
- Canonical class mapping across sources.
- Train, validation, and test split generation.

| Dataset split | Images |
|---|---:|
| Training | 45,460 |
| Validation | 9,275 |
| Testing | 10,132 |
| **Total** | **64,867** |

**Number of canonical classes:** 76

## 🧠 Model Development

The project uses **ResNet50 pretrained on ImageNet** as its feature extraction backbone.

### Training approach

1. Load pretrained ResNet50 weights.
2. Replace the classification head with a custom 76-class classifier.
3. Perform classifier head training.
4. Fine-tune the network using the prepared unified dataset.
5. Evaluate the model on the test split.

### Model configuration

- Architecture: ResNet50
- Pretraining: ImageNet
- Input resolution: 224 × 224
- Dropout: 0.3
- Output classes: 76
- Training strategy: Transfer learning and fine-tuning

### Current evaluation

The epoch-12 checkpoint achieved the following test results:

| Metric | Result |
|---|---:|
| Accuracy | 93.20% |
| Macro F1-score | 81.29% |
| Weighted F1-score | 93.20% |

Performance varies across dataset sources, particularly between controlled and real-world images. Improving generalization to real-world field conditions remains an important objective.

## 🏗️ System Architecture

The current application connects a React frontend to a FastAPI backend, which loads the trained ResNet50 model and performs inference.

```text
                Farmer
                  |
                  v
          React Web Application
                  |
          Upload Plant Image
                  |
                  v
            FastAPI Backend
                  |
          Image Validation
                  |
                  v
          ResNet50 Classifier
                  |
                  v
           Prediction Results
                  |
          Crop / Disease /
          Confidence / Top-5
                  |
                  v
           Farmer Interface
```

### Technology stack

| Component | Technologies |
|---|---|
| Deep Learning | PyTorch, Torchvision |
| Model | ResNet50 |
| Image Processing | Pillow, Torchvision |
| Backend | Python, FastAPI |
| Frontend | React, JavaScript |
| Build Tool | Vite |
| Styling | Tailwind CSS |
| Version Control | Git, GitHub |

## 📁 Project Structure

```text
PlantDiseaseAI/
│
├── backend/
│   └── app/
│       ├── inference/
│       │   └── predictor.py
│       └── main.py
│
├── frontend/
│   └── farmer-app/
│       ├── public/
│       ├── src/
│       │   ├── assets/
│       │   ├── App.jsx
│       │   ├── App.css
│       │   ├── index.css
│       │   └── main.jsx
│       └── package.json
│
├── data/
│   └── metadata/
│
├── ml/
│   ├── evaluation/
│   ├── preprocessing/
│   ├── training/
│   └── models/
│
├── results/
│   └── test_evaluation/
│
├── docs/
│   └── development_progress.md
│
└── README.md
```

## ⚙️ Running the Application Locally

### Prerequisites

- Python 3.10 or compatible version
- Node.js and npm
- Git

### 1. Clone the repository

```bash
git clone https://github.com/A-dit-ya/PlantDiseaseAI.git
cd PlantDiseaseAI
```

### 2. Set up the backend

Create and activate a virtual environment:

```powershell
python -m venv backend/.venv
.\backend\.venv\Scripts\Activate.ps1
```

Install the backend dependencies:

```powershell
pip install fastapi uvicorn python-multipart pillow numpy torch torchvision
```

**Model checkpoint requirement:** The trained checkpoint and unified class mapping are maintained separately from GitHub. Place them at the paths expected by `backend/app/inference/predictor.py`:

- `backups/training_backup/unified_resnet50_last.pth`
- `data/metadata/unified_class_mapping.json`

Start the API from the repository root:

```powershell
python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

API documentation:

`http://127.0.0.1:8000/docs`

Health endpoint:

`http://127.0.0.1:8000/health`

### 3. Set up the frontend

Open another terminal:

```powershell
cd frontend/farmer-app
npm install
npm run dev
```

Open the local development URL displayed by Vite, normally:

`http://localhost:5173`

## 🔄 Future Development

PlantDiseaseAI is under active development. Planned improvements include:

### 1. Feedback-driven learning

- Allow farmers to submit feedback on predictions.
- Collect corrected crop and disease labels.
- Store feedback with prediction and model-version information.

### 2. Automated feedback verification

- Similarity-based image retrieval.
- Ensemble-based prediction agreement.
- Anomaly detection.
- Prediction consistency checks.
- Identification and isolation of uncertain feedback.

### 3. Controlled model improvement

- Build a verified feedback dataset.
- Retrain models using verified samples.
- Evaluate candidate models before deployment.
- Track model versions and support rollback.

### 4. Agentic AI capabilities

- Identify suitable disease-management options.
- Integrate weather information.
- Assess whether environmental conditions are suitable for spraying.
- Generate personalized treatment plans.
- Request farmer approval before consequential actions.

### 5. Web application improvements

- Farmer feedback interface.
- Prediction history.
- User accounts.
- Treatment recommendations.
- Monitoring and administration dashboard.

## ⚠️ Disclaimer

PlantDiseaseAI is an experimental AI-based disease detection project. Predictions may be incorrect, especially for unfamiliar crops, field conditions, or diseases not adequately represented in the training data. Model predictions should not be treated as a substitute for professional agricultural advice.

## 👨‍💻 Developer

Developed as an ongoing AI and computer vision project.

**GitHub:** [A-dit-ya](https://github.com/A-dit-ya)

**Repository:** [PlantDiseaseAI](https://github.com/A-dit-ya/PlantDiseaseAI)

---

*PlantDiseaseAI — Towards smarter, feedback-driven crop disease detection.*