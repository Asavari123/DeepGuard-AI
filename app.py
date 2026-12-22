
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import os
import pandas as pd
from PIL import Image
from datetime import datetime

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="DeepGuard AI",
    page_icon="🔐",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #081426, #101d35);
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #101d35;
}

h1, h2, h3 {
    color: #ffffff;
}

p, label {
    color: #d5e2ff;
}

div.stButton > button {
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 22px;
}

div.stButton > button:hover {
    border: 1px solid #91b8ff;
    color: white;
}

[data-testid="stMetric"] {
    background-color: #172b4d;
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD MODEL AND CONFIGURATION
# --------------------------------------------------

MODEL_PATH = "models/best_deepfake_model_v2.keras"
CONFIG_PATH = "models/model_config.json"

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_data
def load_config():
    with open(CONFIG_PATH, "r") as file:
        return json.load(file)

try:
    model = load_model()
    config = load_config()
    threshold = float(config.get("threshold", 0.80))
    image_size = int(config.get("image_size", 224))

except Exception as error:
    st.error("Unable to load the model or configuration file.")
    st.exception(error)
    st.stop()

# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "history" not in st.session_state:
    st.session_state.history = []

# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.markdown("## 🔐 DeepGuard AI")
st.sidebar.caption("Image Deepfake Detection")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Dashboard",
        "🔍 Image Detection",
        "📊 Prediction History",
        "⚙️ Model Information"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Powered by EfficientNetB0")

# --------------------------------------------------
# HERO SECTION
# --------------------------------------------------

def show_hero():
    st.html("""
    <div style="
        background: linear-gradient(120deg, #142b50, #482b78);
        padding: 35px;
        border-radius: 20px;
        border: 1px solid #526da5;
        margin-bottom: 25px;
    ">
        <h1 style="color: white; margin-bottom: 10px;">
            🔐 DeepGuard AI
        </h1>
        <p style="color: #d5e2ff; font-size: 18px;">
            Advanced Image Intelligence & Deepfake Detection System
        </p>
        <p style="color: #91b8ff; font-size: 14px;">
            POWERED BY DEEP LEARNING • EFFICIENTNETB0
        </p>
    </div>
    """)

# --------------------------------------------------
# IMAGE PREDICTION FUNCTION
# --------------------------------------------------

def predict_image(image):
    image = image.convert("RGB")
    image = image.resize((image_size, image_size))

    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    prediction = model.predict(image_array, verbose=0)[0][0]

    fake_probability = float(prediction)
    real_probability = 1.0 - fake_probability

    if fake_probability >= threshold:
        result = "FAKE"
        confidence = fake_probability
    else:
        result = "REAL"
        confidence = real_probability

    return result, real_probability, fake_probability, confidence

# --------------------------------------------------
# DASHBOARD PAGE
# --------------------------------------------------

if page == "🏠 Dashboard":

    show_hero()

    st.title("Welcome to DeepGuard AI")

    st.write(
        "An AI-based system designed to identify whether an uploaded "
        "image is REAL or FAKE using deep learning."
    )

    st.markdown("### Project Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Model", "EfficientNetB0")

    with col2:
        st.metric("Image Size", f"{image_size} × {image_size}")

    with col3:
        st.metric("Decision Threshold", f"{threshold:.2f}")

    st.markdown("---")

    st.subheader("How It Works")

    step1, step2, step3 = st.columns(3)

    with step1:
        st.markdown("### 1. Upload")
        st.write("Upload an image in JPG, JPEG or PNG format.")

    with step2:
        st.markdown("### 2. Analyze")
        st.write("The deep learning model analyzes the image.")

    with step3:
        st.markdown("### 3. Result")
        st.write("View the predicted REAL or FAKE result.")

    st.info("Open Image Detection from the sidebar to test an image.")

# --------------------------------------------------
# IMAGE DETECTION PAGE
# --------------------------------------------------

elif page == "🔍 Image Detection":

    show_hero()

    st.title("Image Deepfake Detection")

    st.write("Upload an image to check whether it is REAL or FAKE.")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Uploaded Image")
            st.image(image, use_container_width=True)

        with col2:
            st.subheader("Detection")

            if st.button("🔍 Analyze Image", use_container_width=True):

                with st.spinner("Analyzing image..."):

                    result, real_prob, fake_prob, confidence = predict_image(image)

                st.markdown("---")

                if result == "REAL":
                    st.success("✅ REAL IMAGE")
                else:
                    st.error("⚠️ FAKE IMAGE")

                st.metric(
                    "Prediction Confidence",
                    f"{confidence * 100:.2f}%"
                )

                st.markdown("### Probability Distribution")

                st.write(f"REAL Probability: {real_prob * 100:.2f}%")
                st.progress(real_prob)

                st.write(f"FAKE Probability: {fake_prob * 100:.2f}%")
                st.progress(fake_prob)

                st.session_state.history.append({
                    "Image Name": uploaded_file.name,
                    "Prediction": result,
                    "Confidence": round(confidence * 100, 2),
                    "Date & Time": datetime.now().strftime(
                        "%d-%m-%Y %H:%M:%S"
                    )
                })

                st.caption(
                    "This is an AI model prediction, not a guarantee "
                    "that the image is authentic or manipulated."
                )

# --------------------------------------------------
# PREDICTION HISTORY PAGE
# --------------------------------------------------

elif page == "📊 Prediction History":

    show_hero()

    st.title("Prediction History")

    if len(st.session_state.history) == 0:

        st.info("No predictions available yet. Analyze an image first.")

    else:

        history_df = pd.DataFrame(st.session_state.history)

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        col1, col2 = st.columns(2)

        with col1:
            csv_data = history_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                "⬇️ Download History CSV",
                data=csv_data,
                file_name="deepfake_prediction_history.csv",
                mime="text/csv"
            )

        with col2:
            if st.button("🗑️ Clear History"):
                st.session_state.history = []
                st.rerun()

# --------------------------------------------------
# MODEL INFORMATION PAGE
# --------------------------------------------------

elif page == "⚙️ Model Information":

    show_hero()

    st.title("Model Information")

    st.markdown("### Deep Learning Model")

    st.write("**Model Name:** EfficientNetB0")
    st.write("**Model Version:** V2")
    st.write("**Framework:** TensorFlow / Keras")
    st.write(f"**Input Image Size:** {image_size} × {image_size}")
    st.write(f"**Decision Threshold:** {threshold}")
    st.write("**Output Classes:** REAL and FAKE")

    st.markdown("---")

    st.markdown("### Model Architecture")

    st.write("""
    1. Input Image
    2. Image Resizing
    3. EfficientNetB0 Feature Extraction
    4. Global Average Pooling
    5. Dropout Layer
    6. Dense Output Layer
    7. Sigmoid Activation
    """)

    st.markdown("---")

    st.markdown("### Technologies Used")

    st.write("""
    - Python
    - TensorFlow
    - Keras
    - EfficientNetB0
    - Streamlit
    - NumPy
    - Pandas
    - Pillow
    """)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.html("""
<div style="
    text-align: center;
    padding: 25px;
    color: #a9bad9;
">
    <h3 style="color: white;">🔐 DeepGuard AI</h3>
    <p>AI-Based Deepfake Image Detection System</p>
    <small>
        Developed using Python, TensorFlow,
        EfficientNetB0 and Streamlit
    </small>
</div>
""")
