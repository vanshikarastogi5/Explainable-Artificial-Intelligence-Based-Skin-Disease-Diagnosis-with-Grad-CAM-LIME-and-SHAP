"""
config.py
Central configuration for the XAI Skin Disease Diagnosis project.
"""

import os

# =============================================================================
# PATHS
# =============================================================================

# Project Root
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Dataset Location (D Drive)
DATA_DIR = r"D:\skin disease"

# Output Folders
RESULTS_DIR = os.path.join(BASE_DIR, "results")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
XAI_OUTPUT_DIR = os.path.join(RESULTS_DIR, "xai_outputs")
PLOT_DIR = os.path.join(RESULTS_DIR, "plots")

# Create folders if they don't exist
for folder in [
    RESULTS_DIR,
    CHECKPOINT_DIR,
    XAI_OUTPUT_DIR,
    PLOT_DIR,
]:
    os.makedirs(folder, exist_ok=True)

# =============================================================================
# DATASET
# =============================================================================

# Folder names inside D:\skin disease
CLASSES = [
    "AK",
    "BCC",
    "BKL",
    "DF",
    "MEL",
    "NV",
    "SCC",
    "VASC",
]

CLASS_NAMES = {
    "AK": "Actinic Keratosis",
    "BCC": "Basal Cell Carcinoma",
    "BKL": "Benign Keratosis",
    "DF": "Dermatofibroma",
    "MEL": "Melanoma",
    "NV": "Melanocytic Nevus",
    "SCC": "Squamous Cell Carcinoma",
    "VASC": "Vascular Lesion",
}

NUM_CLASSES = len(CLASSES)

IMG_SIZE = 224

TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

RANDOM_SEED = 42

# =============================================================================
# TRAINING
# =============================================================================

BATCH_SIZE = 32

NUM_EPOCHS = 30

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-5

LR_SCHEDULER = "cosine"

EARLY_STOPPING_PATIENCE = 5

# =============================================================================
# MODEL
# =============================================================================

AVAILABLE_MODELS = [
    "resnet50",
    "efficientnet",
    "vit",
]

DEFAULT_MODEL = "efficientnet"

PRETRAINED = True

DROPOUT_RATE = 0.3

# =============================================================================
# DATA AUGMENTATION
# =============================================================================

AUGMENTATION = {
    "horizontal_flip": True,
    "vertical_flip": True,
    "rotation_limit": 30,
    "brightness": 0.2,
    "contrast": 0.2,
    "zoom": 0.1,
}

# =============================================================================
# XAI
# =============================================================================

XAI_METHODS = [
    "gradcam",
    "lime",
    "shap",
]

GRADCAM_TARGET_LAYER = "layer4"

LIME_NUM_SAMPLES = 1000

LIME_NUM_FEATURES = 10

SHAP_N_SAMPLES = 50

# =============================================================================
# EVALUATION
# =============================================================================

EVAL_METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "auc_roc",
]

# =============================================================================
# FAIRNESS
# =============================================================================

FITZPATRICK_GROUPS = {
    "light": [1, 2],
    "medium": [3, 4],
    "dark": [5, 6],
}

# =============================================================================
# LOGGING
# =============================================================================

LOG_INTERVAL = 10

SAVE_BEST_ONLY = True