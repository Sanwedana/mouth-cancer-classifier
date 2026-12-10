
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd

from PIL import Image
from pathlib import Path
from datetime import datetime


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="OralAI | Medical AI Research",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "best_finetuned_model.keras"

CLASS_NAMES = [
    "Normal",
    "Variation",
    "OPMD",
    "Cancer"
]

IMAGE_SIZE = (224, 224)

# Match the preprocessing used in your successful
# Google Colab single-image prediction.
# Verify against the original training pipeline.
PREPROCESSING = "raw"


# =====================================================
# 2. MEDICAL TEAL THEME
# =====================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F3F8F9;
    color: #193B46;
}

/* Main content */
.main .block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #E5F1F2;
    border-right: 1px solid #D4E5E7;
}

[data-testid="stSidebar"] * {
    color: #193B46 !important;
}

/* Sidebar radio options */
[data-testid="stSidebar"] label {
    font-weight: 500;
}

/* Main text */
.stApp p,
.stApp li,
.stApp label,
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp [data-testid="stMarkdownContainer"] {
    color: #193B46;
}

/* Main heading */
.main-title {
    color: #123C48 !important;
    font-size: 36px;
    font-weight: 800;
    margin-bottom: 5px;
}

/* Subtitle */
.subtitle {
    color: #657E87 !important;
    font-size: 15px;
    margin-bottom: 25px;
}

/* Section headings */
.section-heading {
    color: #123C48 !important;
    font-size: 22px;
    font-weight: 700;
    margin-top: 20px;
    margin-bottom: 12px;
}

/* Dashboard information cards */
.info-card {
    background-color: #FFFFFF;
    border: 1px solid #DCE9EA;
    border-radius: 14px;
    padding: 22px;
    min-height: 130px;
    box-shadow: 0 3px 12px rgba(25, 59, 70, 0.04);
}

.info-card h3 {
    color: #087F83 !important;
    font-size: 25px;
    margin-top: 12px;
}

.card-label {
    color: #71868D !important;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.7px;
}

/* Prediction result cards */
.result-card {
    background-color: #FFFFFF;
    border: 1px solid #DCE9EA;
    border-left: 5px solid #0B9690;
    border-radius: 13px;
    padding: 22px;
    box-shadow: 0 3px 12px rgba(25, 59, 70, 0.04);
}

.result-label {
    color: #71868D !important;
    font-size: 13px;
    font-weight: 600;
}

.result-value {
    color: #087F83 !important;
    font-size: 30px;
    font-weight: 800;
    margin-top: 8px;
}

/* Buttons */
.stButton > button {
    background-color: #087F83 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 9px !important;
    min-height: 45px;
    font-weight: 650;
    transition: 0.2s;
}

.stButton > button p {
    color: #FFFFFF !important;
}

.stButton > button:hover {
    background-color: #06676B !important;
    border: none !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background-color: #FFFFFF;
    border: 1px dashed #91B9BC;
    border-radius: 12px;
    padding: 15px;
}

/* Tables */
[data-testid="stDataFrame"] {
    background-color: #FFFFFF;
    border-radius: 10px;
}

/* Metrics */
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #DCE9EA;
    padding: 15px;
    border-radius: 12px;
}

/* Disclaimer */
.disclaimer {
    background-color: #FFF7E8;
    border: 1px solid #F1D9A9;
    border-radius: 10px;
    padding: 16px;
    color: #76551C !important;
    font-size: 13px;
    line-height: 1.6;
}

.disclaimer b {
    color: #76551C !important;
}

/* Top header */
[data-testid="stHeader"] {
    background-color: #F3F8F9;
}

/* Hide default footer */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD TRAINED MODEL
# =====================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(
        str(MODEL_PATH)
    )


try:
    model = load_model()

except Exception as error:

    st.error(f"Model loading failed: {error}")

    st.info(
        "Make sure best_finetuned_model.keras "
        "is present in your project folder."
    )

    st.stop()


# =====================================================
# 4. IMAGE PREPROCESSING
# =====================================================

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize(IMAGE_SIZE)

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    if PREPROCESSING == "mobilenet":

        image_array = (
            tf.keras.applications.mobilenet_v2
            .preprocess_input(image_array)
        )

    elif PREPROCESSING == "raw":

        pass

    else:

        raise ValueError(
            "Invalid preprocessing configuration."
        )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# =====================================================
# 5. MODEL PREDICTION
# =====================================================

def predict_image(image):

    processed_image = preprocess_image(image)

    predictions = model.predict(
        processed_image,
        verbose=0
    )[0]

    if len(predictions) != len(CLASS_NAMES):

        raise ValueError(
            "Model output does not match four classes."
        )

    # Convert logits to probabilities if needed.
    if (
        np.any(predictions < 0)
        or np.any(predictions > 1)
        or not np.isclose(
            np.sum(predictions),
            1.0,
            atol=0.01
        )
    ):

        exp_values = np.exp(
            predictions - np.max(predictions)
        )

        predictions = (
            exp_values / np.sum(exp_values)
        )

    predicted_index = int(
        np.argmax(predictions)
    )

    predicted_class = CLASS_NAMES[
        predicted_index
    ]

    confidence = float(
        predictions[predicted_index] * 100
    )

    return predicted_class, predictions, confidence


# =====================================================
# 6. SESSION STATE
# =====================================================

if "history" not in st.session_state:

    st.session_state.history = []

if "latest_result" not in st.session_state:

    st.session_state.latest_result = None


# =====================================================
# 7. SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    st.markdown(
        """
        <h1 style="color:#087F83 !important;">
        🧬 OralAI
        </h1>
        <p style="color:#71868D !important;">
        Mouth Lesion Classification
        </p>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Analyze Image",
            "Prediction History",
            "About the Model"
        ]
    )

    st.divider()

    st.markdown("### MODEL INFORMATION")

    st.write("**Architecture:** MobileNetV2")

    st.write("**Input:** 224 × 224 RGB")

    st.write("**Classes:** 4")

    st.write("**Framework:** TensorFlow / Keras")

    st.divider()

    st.caption(
        "Academic Research Prototype"
    )


# =====================================================
# 8. DASHBOARD
# =====================================================

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">'
        'Welcome to OralAI'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'AI-powered experimental mouth lesion '
        'image classification platform'
        '</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("""
        <div class="info-card">
            <div class="card-label">MODEL ARCHITECTURE</div>
            <h3>MobileNetV2</h3>
            <p>Transfer Learning</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="info-card">
            <div class="card-label">CLASSIFICATION CLASSES</div>
            <h3>04 Classes</h3>
            <p>Four-class classification</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:

        st.markdown("""
        <div class="info-card">
            <div class="card-label">MODEL INPUT SIZE</div>
            <h3>224 × 224</h3>
            <p>RGB images</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    st.markdown(
        '<div class="section-heading">'
        'Project Overview'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        "OralAI is an academic research prototype "
        "that uses a fine-tuned MobileNetV2 model "
        "to classify uploaded mouth images into "
        "four dataset categories."
    )

    st.markdown(
        '<div class="section-heading">'
        'Classification Categories'
        '</div>',
        unsafe_allow_html=True
    )

    category_col1, category_col2 = st.columns(2)

    with category_col1:

        st.markdown("""
        <div class="info-card">
            <h3>Normal</h3>
            <p>Normal category in the research dataset.</p>
        </div>
        """, unsafe_allow_html=True)

        st.write("")

        st.markdown("""
        <div class="info-card">
            <h3>OPMD</h3>
            <p>Oral potentially malignant disorders category.</p>
        </div>
        """, unsafe_allow_html=True)

    with category_col2:

        st.markdown("""
        <div class="info-card">
            <h3>Variation</h3>
            <p>Variation category in the research dataset.</p>
        </div>
        """, unsafe_allow_html=True)

        st.write("")

        st.markdown("""
        <div class="info-card">
            <h3>Cancer</h3>
            <p>Cancer category in the research dataset.</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    st.info(
        "Select Analyze Image from the sidebar "
        "to upload and classify an image."
    )


# =====================================================
# 9. ANALYZE IMAGE
# =====================================================

elif page == "Analyze Image":

    st.markdown(
        '<div class="main-title">'
        'Image Analysis'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Upload a mouth image for experimental '
        'AI classification.'
        '</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        try:

            image = Image.open(
                uploaded_file
            ).convert("RGB")

            left, right = st.columns(
                [1, 1],
                gap="large"
            )

            with left:

                st.markdown("### Uploaded Image")

                st.image(
                    image,
                    use_container_width=True
                )

                st.caption(
                    f"Dimensions: {image.width} × {image.height}"
                )

            with right:

                st.markdown("### AI Classification")

                st.write(
                    "Click the button below to run "
                    "the trained MobileNetV2 model."
                )

                if st.button(
                    "Analyze Image",
                    type="primary",
                    use_container_width=True
                ):

                    with st.spinner(
                        "Analyzing image..."
                    ):

                        predicted_class, scores, confidence = (
                            predict_image(image)
                        )

                        st.session_state.latest_result = {
                            "class": predicted_class,
                            "scores": scores.tolist(),
                            "confidence": confidence
                        }

                        st.session_state.history.append({
                            "Date": datetime.now().strftime(
                                "%d-%m-%Y %H:%M:%S"
                            ),
                            "Predicted Class": predicted_class,
                            "Model Score (%)": round(
                                confidence, 2
                            )
                        })

            # Display result after prediction
            result = st.session_state.latest_result

            if result is not None:

                st.divider()

                st.markdown(
                    '<div class="section-heading">'
                    'Classification Results'
                    '</div>',
                    unsafe_allow_html=True
                )

                result_col1, result_col2 = st.columns(2)

                with result_col1:

                    st.markdown(
                        f"""
                        <div class="result-card">
                            <div class="result-label">
                                MODEL-PREDICTED CLASS
                            </div>
                            <div class="result-value">
                                {result["class"]}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                with result_col2:

                    st.markdown(
                        f"""
                        <div class="result-card">
                            <div class="result-label">
                                MODEL OUTPUT SCORE
                            </div>
                            <div class="result-value">
                                {result["confidence"]:.2f}%
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                st.write("")

                st.markdown(
                    '<div class="section-heading">'
                    'Class-wise Output Scores'
                    '</div>',
                    unsafe_allow_html=True
                )

                score_df = pd.DataFrame({
                    "Class": CLASS_NAMES,
                    "Score (%)": [
                        round(float(score) * 100, 2)
                        for score in result["scores"]
                    ]
                })

                st.bar_chart(
                    score_df,
                    x="Class",
                    y="Score (%)",
                    color="#087F83",
                    horizontal=True
                )

                st.dataframe(
                    score_df,
                    use_container_width=True,
                    hide_index=True
                )

                st.caption(
                    "Scores represent the model's output. "
                    "They are not calibrated medical probabilities."
                )

        except Exception as error:

            st.error(
                f"Image processing error: {error}"
            )

    else:

        st.info(
            "Please upload a JPG, JPEG or PNG image."
        )


# =====================================================
# 10. PREDICTION HISTORY
# =====================================================

elif page == "Prediction History":

    st.markdown(
        '<div class="main-title">'
        'Prediction History'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Previous classifications in this browser session'
        '</div>',
        unsafe_allow_html=True
    )

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download History CSV",
            data=history_df.to_csv(index=False),
            file_name="oralai_history.csv",
            mime="text/csv"
        )

        if st.button("Clear History"):

            st.session_state.history = []

            st.session_state.latest_result = None

            st.rerun()

    else:

        st.info(
            "No prediction history available yet."
        )


# =====================================================
# 11. ABOUT THE MODEL
# =====================================================

elif page == "About the Model":

    st.markdown(
        '<div class="main-title">'
        'About the Model'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("### MobileNetV2 Architecture")

    st.write(
        "MobileNetV2 is a lightweight convolutional "
        "neural network architecture used for image "
        "feature extraction and classification."
    )

    st.markdown("### Project Configuration")

    st.write("**Model:** Fine-tuned MobileNetV2")

    st.write("**Input dimensions:** 224 × 224")

    st.write("**Output categories:** Normal, Variation, OPMD, Cancer")

    st.write("**Framework:** TensorFlow and Keras")

    st.markdown("### Experimental Evaluation")

    st.metric(
        "Previously measured test accuracy",
        "83.42%"
    )

    st.write(
        "This result was measured on the project's "
        "existing test dataset. It does not establish "
        "clinical accuracy or diagnostic reliability."
    )

    st.markdown("### Research Limitations")

    st.write(
        "- Imbalanced dataset distribution."
    )

    st.write(
        "- Limited test samples in some categories."
    )

    st.write(
        "- Requires additional independent validation."
    )

    st.write(
        "- Not validated for clinical use."
    )


# =====================================================
# 12. FOOTER AND DISCLAIMER
# =====================================================

st.divider()

st.markdown("""
<div class="disclaimer">
<b>IMPORTANT RESEARCH DISCLAIMER</b><br><br>

OralAI is an experimental academic research prototype.
It is not a clinically validated diagnostic system.

The model's output must not be used to diagnose,
exclude, or make treatment decisions about any disease.

Please consult a qualified healthcare professional
for medical assessment.
</div>
""", unsafe_allow_html=True)

st.write("")

st.caption(
    "OralAI | Academic Research Project | "
    "Python · TensorFlow · MobileNetV2 · Streamlit"
)
