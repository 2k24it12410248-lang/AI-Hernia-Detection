from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# ------------------------- App configuration -------------------------
st.set_page_config(
    page_title="Hernia AI | Chest X-ray Research",
    page_icon="🩻",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "hernia_densenet121.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["Normal", "Hernia"]  # Must match the class-index order used in training.
CONFIDENCE_THRESHOLD = 0.78

# This preprocessing must match the preprocessing used during model training.
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def build_model():
    """Create the DenseNet121 architecture used by the project notebook."""
    model = models.densenet121(weights=None)
    model.classifier = nn.Sequential(
        nn.Linear(1024, 256),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(256, 2),
    )
    return model


@st.cache_resource
def load_model():
    """Load trained weights. Return None when no trained checkpoint exists."""
    if not MODEL_PATH.is_file():
        return None

    model = build_model()
    try:
        state_dict = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
        model.load_state_dict(state_dict)
    except Exception as exc:
        raise RuntimeError(
            "The model checkpoint could not be loaded. Confirm that it is a "
            "DenseNet121 state_dict with the same classifier and class order "
            "used during training."
        ) from exc

    model.to(DEVICE)
    model.eval()
    return model


def predict(image: Image.Image, model):
    """Return predicted class and class probabilities for one image."""
    image_tensor = IMAGE_TRANSFORM(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        logits = model(image_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
    predicted_index = int(torch.argmax(probabilities).item())
    return CLASS_NAMES[predicted_index], probabilities.detach().cpu().tolist()


# ------------------------------ Sidebar ------------------------------
st.sidebar.title("🩻 Hernia AI")
st.sidebar.caption("Chest X-ray research prototype")
page = st.sidebar.radio("Navigation", ["Home", "X-ray Prediction", "About & Limitations"])
st.sidebar.divider()
st.sidebar.caption("For academic research only — not a medical device.")

# ------------------------------- Pages --------------------------------
if page == "Home":
    st.title("Hernia Detection from Chest X-rays")
    st.subheader("AI-assisted research screening interface")
    st.write(
        "This application is a front end for an experimental two-class "
        "chest X-ray model. It is designed to connect to the DenseNet121 "
        "checkpoint trained in the accompanying Colab notebook."
    )
    col1, col2, col3 = st.columns(3)
    col1.metric("Model architecture", "DenseNet121")
    col2.metric("Input size", "224 × 224")
    col3.metric("Output classes", "2")
    st.info("Open **X-ray Prediction** in the sidebar to upload an image.")
    if MODEL_PATH.is_file():
        st.success("Trained DenseNet121 checkpoint found and ready to load.")
    else:
        st.warning("Trained model file not found. Check `models/hernia_densenet121.pth`.")

elif page == "X-ray Prediction":
    st.title("Chest X-ray Prediction")
    st.write("Upload a JPG, JPEG, or PNG chest X-ray image.")
    uploaded_file = st.file_uploader(
        "Choose an X-ray image", type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert("RGB")
            left, right = st.columns([1, 1])
            with left:
                st.image(image, caption="Uploaded image", use_container_width=True)
            with right:
                st.subheader("Analysis")
                if not MODEL_PATH.is_file():
                    st.error("Trained model file not found.")
                    st.code("models/hernia_densenet121.pth")
                    st.write(
                        "Add the trained checkpoint from your Colab training "
                        "run, then restart the Streamlit app. No prediction "
                        "is generated without real trained weights."
                    )
                elif st.button("Analyze X-ray", type="primary"):
                    try:
                        model = load_model()
                        label, probabilities = predict(image, model)
                        confidence = probabilities[CLASS_NAMES.index(label)]
                        st.subheader(f"Model output: {label}")
                        st.metric("Model confidence", f"{confidence * 100:.1f}%")
                        st.write("Class probability scores")
                        st.progress(float(probabilities[0]), text=f"Normal: {probabilities[0] * 100:.1f}%")
                        st.progress(float(probabilities[1]), text=f"Hernia: {probabilities[1] * 100:.1f}%")
                        if confidence < CONFIDENCE_THRESHOLD:
                            st.warning(
                                "The model confidence is below the project's "
                                "78% review threshold. Treat this output as uncertain."
                            )
                        st.caption(
                            "The 78% value is a confidence threshold, not a claim "
                            "of 78% accuracy."
                        )
                    except Exception as exc:
                        st.exception(exc)
        except Exception as exc:
            st.error(f"Could not read the uploaded image: {exc}")

elif page == "About & Limitations":
    st.title("About this project")
    st.markdown(
        """
        **Project:** Hernia Detection from Chest X-rays  
        **Classifier:** DenseNet121  
        **Input:** 224 × 224 pixels  
        **Classes:** Normal and Hernia  
        **Explainability:** Grad-CAM integration is not included in this first website version.

        ### Important limitations
        - This is an academic research prototype, not a clinically validated diagnostic system.
        - Model outputs may be wrong, including on images from different datasets or hospitals.
        - The checkpoint, class-index order, and image preprocessing must match the training notebook.
        - Do not use this application to make medical decisions. A qualified radiologist must interpret medical images.
        """
    )

st.divider()
st.caption("Hernia AI Research Project • Educational use only")
