import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image

# ✅ Page config must be the first Streamlit command
st.set_page_config(page_title="Lung Cancer Detection", page_icon="🫁", layout="centered")

# Load the trained model
@st.cache_resource
def load_cancer_model():
    model = load_model("lung_cancer_model.h5")
    return model

model = load_cancer_model()

# App title
st.markdown(
    "<h1 style='text-align: center; color: #1E90FF;'>🫁 Lung Cancer Detection</h1>",
    unsafe_allow_html=True
)

# Upload section with custom styling
st.markdown(
    """
    <div style="
        background: linear-gradient(135deg, #f3ec78, #af4261);
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        color: white;
        font-size: 18px;
        font-weight: bold;
        box-shadow: 0px 4px 12px rgba(0,0,0,0.2);
    ">
        📤 Upload a Lung CT/X-ray Image
    </div>
    """,
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display uploaded image in styled card
    st.markdown(
        """
        <div style="padding:10px; border-radius:10px; border:2px solid #ddd; box-shadow:0px 4px 10px rgba(0,0,0,0.15); text-align:center;">
            <p style="color:#1E90FF; font-weight:bold;">🖼 Uploaded Image Preview</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, use_column_width=True)

    # Preprocess image (assuming model expects 224x224 RGB)
    img = image.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    prediction = model.predict(img_array)
    prob = float(prediction[0][0])

    # Result heading
    st.markdown(
        "<h2 style='color:#8A2BE2;'>🔍 Prediction Result</h2>",
        unsafe_allow_html=True
    )

    # Show result with colorful card
    if prob > 0.5:  # Assuming >0.5 means cancer
        st.markdown(
            f"""
            <div style="background-color:#ff4d4d; padding:15px; border-radius:12px; text-align:center; color:white; font-size:20px; font-weight:bold;">
                ⚠️ Cancer Detected (Probability: {prob:.2f})
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"""
            <div style="background-color:#4CAF50; padding:15px; border-radius:12px; text-align:center; color:white; font-size:20px; font-weight:bold;">
                ✅ No Cancer Detected (Probability: {1-prob:.2f})
            </div>
            """,
            unsafe_allow_html=True
        )

# Footer
st.markdown(
    "<hr><p style='text-align:center; color:gray;'>🔹 Powered by Deep Learning & Streamlit</p>",
    unsafe_allow_html=True
)
