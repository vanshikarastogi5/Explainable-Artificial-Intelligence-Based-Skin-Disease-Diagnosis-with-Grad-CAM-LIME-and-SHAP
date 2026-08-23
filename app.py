# ===========================
# Disease Information
# ===========================

DISEASE_INFO = {

    "AK": {
        "Symptoms": "Rough, scaly patch on the skin.",
        "Cause": "Long-term sun exposure.",
        "Treatment": "Cryotherapy, topical medication, laser therapy.",
        "Prevention": "Use sunscreen and avoid excessive UV exposure."
    },

    "BCC": {
        "Symptoms": "Pearly or waxy bump.",
        "Cause": "UV radiation damage.",
        "Treatment": "Surgery, Mohs surgery, radiation.",
        "Prevention": "Wear sunscreen and protective clothing."
    },

    "BKL": {
        "Symptoms": "Brown, black or tan growth.",
        "Cause": "Ageing and sun exposure.",
        "Treatment": "Usually no treatment required.",
        "Prevention": "Regular skin examination."
    },

    "DF": {
        "Symptoms": "Small firm skin nodule.",
        "Cause": "Minor skin injury.",
        "Treatment": "Usually observation only.",
        "Prevention": "Avoid skin trauma."
    },

    "MEL": {
        "Symptoms": "Irregular dark mole.",
        "Cause": "Skin cell mutation.",
        "Treatment": "Early surgical removal.",
        "Prevention": "Regular skin screening."
    },

    "NV": {
        "Symptoms": "Common mole.",
        "Cause": "Melanocyte growth.",
        "Treatment": "Usually not required.",
        "Prevention": "Monitor for changes."
    },

    "SCC": {
        "Symptoms": "Red scaly patch or sore.",
        "Cause": "Long-term UV exposure.",
        "Treatment": "Surgery, radiation.",
        "Prevention": "Sun protection."
    },

    "VASC": {
        "Symptoms": "Red or purple vascular lesion.",
        "Cause": "Blood vessel abnormality.",
        "Treatment": "Laser therapy if needed.",
        "Prevention": "Generally not preventable."
    }

}
import os
import torch
import streamlit as st
from PIL import Image
import torchvision.transforms as transforms
from xai.gradcam import GradCAMPlusPlus, overlay_heatmap
import cv2
import numpy as np
import tempfile

from xai.Lime_explainer import LIMEExplainer
from xai.shap_explainer import (
    SHAPExplainer,
    build_background_tensor,
)

from config import (
    IMG_SIZE,
    CLASS_NAMES,
    DEFAULT_MODEL,
    CHECKPOINT_DIR,
)

from models.efficientnet_model import build_efficientnet
from models.resnet50_model import build_resnet50
from models.vit_model import build_vit


# ===========================
# Page Configuration
# ===========================

st.set_page_config(
    page_title="XAI Skin Disease Diagnosis",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 Explainable AI Skin Disease Diagnosis")

st.write(
    "Upload a dermoscopic skin image and get the predicted disease "
    "along with Explainable AI visualizations."
)


# ===========================
# Device
# ===========================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ===========================
# Load Model
# ===========================

@st.cache_resource
def load_model():

    checkpoint_path = os.path.join(
        CHECKPOINT_DIR,
        f"{DEFAULT_MODEL}_best.pth"
    )

    if DEFAULT_MODEL == "efficientnet":
        model = build_efficientnet()

    elif DEFAULT_MODEL == "resnet50":
        model = build_resnet50()

    else:
        model = build_vit()

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    model.load_state_dict(
        checkpoint["state_dict"]
    )

    model.to(device)
    model.eval()

    return model


model = load_model()
# ===========================
# SHAP Background
# ===========================

from data.data_loader import get_dataloaders

train_loader, _, _ = get_dataloaders()

background = build_background_tensor(
    train_loader,
    n_samples=3,
    device=device
)

shap_explainer = SHAPExplainer(
    model,
    background,
    device
)


# ===========================
# Image Transform
# ===========================

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])
# ===========================
# Image Upload
# ===========================

uploaded_file = st.file_uploader(
    "Upload Skin Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Uploaded Image")
        st.image(
            image,
            caption="Input Image",
            use_container_width=True
        )

    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():

        output = model(input_tensor)

        probabilities = torch.softmax(output, dim=1)

        confidence, prediction = torch.max(probabilities, dim=1)

    predicted_class = list(CLASS_NAMES.keys())[prediction.item()]

    disease_name = CLASS_NAMES[predicted_class]

    with col2:

        st.subheader("Prediction")

        st.success(
            f"Predicted Disease: {disease_name}"
        )

        st.info(
            f"Confidence: {confidence.item()*100:.2f}%"
        )

        st.subheader("Class Probabilities")

        probs = probabilities.squeeze().cpu().numpy()

        for i, cls in enumerate(CLASS_NAMES.keys()):
            st.write(
                f"{CLASS_NAMES[cls]} : {probs[i]*100:.2f}%"
            )
# ===========================
# Grad-CAM
# ===========================

st.subheader("🔥 Grad-CAM Explanation")

try:

    if DEFAULT_MODEL == "efficientnet":

        target_layer = model.backbone.conv_head

    elif DEFAULT_MODEL == "resnet50":

        target_layer = model.layer4[-1]

    else:

        target_layer = model.backbone.blocks[-1]

    gradcam = GradCAMPlusPlus(
        model,
        target_layer
    )

    heatmap, _, _ = gradcam.generate(input_tensor)

    original = np.array(
        image.resize((IMG_SIZE, IMG_SIZE))
    )

    overlay = overlay_heatmap(
        heatmap,
        original
    )

    col1, col2 = st.columns(2)

    with col1:

        st.image(
            heatmap,
            caption="Grad-CAM Heatmap",
            use_container_width=True,
            clamp=True
        )

    with col2:

        st.image(
            overlay,
            caption="Grad-CAM Overlay",
            use_container_width=True
        )

except Exception as e:

    st.error(f"Grad-CAM Error: {e}")
    # ===========================
# LIME
# ===========================

st.subheader("🟢 LIME Explanation")

try:

    # Save uploaded image temporarily
    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".jpg"
    ) as tmp:

        image.save(tmp.name)

        temp_path = tmp.name

    lime = LIMEExplainer(
        model,
        device
    )

    result = lime.explain(
        temp_path
    )

    lime_image = result["temp"]

    st.image(
        lime_image,
        caption="LIME Explanation",
        use_container_width=True
    )

except Exception as e:

    st.error(
        f"LIME Error : {e}"
    )
    # ===========================
# SHAP
# ===========================

st.subheader("🔵 SHAP Explanation")

try:

    result = shap_explainer.explain(
        temp_path
    )

    shap_fig = shap_explainer.visualize(
        result
    )

    st.pyplot(shap_fig)

    st.success("SHAP explanation generated successfully.")

except Exception as e:

    st.error(
        f"SHAP Error : {e}"
    )
    # ===========================
# Disease Information
# ===========================

st.subheader("📋 Disease Information")

if "predicted_class" in dir() and predicted_class:
    info = DISEASE_INFO.get(predicted_class)
else:
    info = None
    st.info("Upload an image above to see disease information.")
if info:

    st.markdown(
        f"### {disease_name}"
    )

    st.write(
        f"**Symptoms:** {info['Symptoms']}"
    )

    st.write(
        f"**Cause:** {info['Cause']}"
    )

    st.write(
        f"**Treatment:** {info['Treatment']}"
    )

    st.write(
        f"**Prevention:** {info['Prevention']}"
    )
    st.markdown("---")

st.caption(
    "Developed using EfficientNet + Grad-CAM + LIME + SHAP | Explainable AI Skin Disease Diagnosis"
)