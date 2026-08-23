# XAI for Skin Disease Diagnosis
**Explainable Artificial Intelligence for Dermatology**  
*Tulika Dabral & Vanshika Rastogi*

---

## Project Overview
An end-to-end pipeline that trains deep learning models for multi-class skin lesion classification and applies Grad-CAM, LIME, and SHAP to make predictions interpretable for dermatologists.

## Project Structure
```
xai_skin_disease/
├── data/
│   └── data_loader.py          # ISIC dataset download & preprocessing
├── models/
│   ├── resnet50_model.py        # ResNet50 with transfer learning
│   ├── efficientnet_model.py    # EfficientNet-B3 with transfer learning
│   └── vit_model.py            # Vision Transformer model
├── xai/
│   ├── gradcam.py              # Grad-CAM implementation
│   ├── lime_explainer.py       # LIME explanation
│   └── shap_explainer.py       # SHAP explanation
├── evaluation/
│   ├── metrics.py              # Accuracy, F1, AUC-ROC, Confusion Matrix
│   └── fairness.py             # Skin tone fairness evaluation
├── utils/
│   ├── config.py               # All hyperparameters & paths
│   └── visualizer.py           # Plotting utilities
├── results/                    # Saved outputs, plots, reports
├── notebooks/
│   └── full_pipeline_demo.ipynb  # End-to-end Jupyter walkthrough
├── train.py                    # Main training script
├── evaluate.py                 # Model evaluation script
├── explain.py                  # XAI explanation script
├── compare_xai.py              # Compare Grad-CAM vs LIME vs SHAP
├── requirements.txt
└── README.md
```

## Setup & Installation

```bash
# 1. Clone or download the project
cd xai_skin_disease

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download ISIC dataset (see data/data_loader.py for instructions)
python data/data_loader.py
```

## Usage

### Step 1: Train a model
```bash
python train.py --model efficientnet --epochs 30 --batch_size 32
```

### Step 2: Evaluate the model
```bash
python evaluate.py --model_path results/best_model.pth
```

### Step 3: Generate XAI explanations
```bash
python explain.py --model_path results/best_model.pth --xai gradcam --image_path sample.jpg
```

### Step 4: Compare all XAI methods
```bash
python compare_xai.py --model_path results/best_model.pth
```

## Disease Classes (ISIC Dataset)
| Class | Description |
|-------|-------------|
| mel | Melanoma |
| nv | Melanocytic Nevus |
| bcc | Basal Cell Carcinoma |
| akiec | Actinic Keratosis |
| bkl | Benign Keratosis |
| df | Dermatofibroma |
| vasc | Vascular Lesion |

## Research Gaps Addressed
1. Real-world clinical validation (structured dermatologist feedback loop)
2. Standardized XAI evaluation metrics
3. Skin tone fairness evaluation (Fitzpatrick scale)
4. Dermatologist-centered assessment module
5. Computational cost comparison
6. Black-box explainability (all 3 XAI methods)
7. Coarse heatmap mitigation (Grad-CAM++ variant)