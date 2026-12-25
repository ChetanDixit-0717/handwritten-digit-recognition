import streamlit as st
import numpy as np
from io import BytesIO
from PIL import Image, ImageOps
from streamlit_drawable_canvas import st_canvas

from src.predict import predict_digit


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="DigitAI | Handwritten Digit Recognition",
    page_icon="🔢",
    layout="wide"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
    .main-title {
        font-size: 2.7rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0;
    }

    .subtitle {
        text-align: center;
        color: #9CA3AF;
        font-size: 1.05rem;
        margin-bottom: 2rem;
    }

    .section-title {
        font-size: 1.35rem;
        font-weight: 700;
    }

    .result-card {
        padding: 24px;
        border-radius: 15px;
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.3);
        text-align: center;
    }

    .result-digit {
        font-size: 4rem;
        font-weight: 800;
        color: #10B981;
    }

    .footer {
        text-align: center;
        color: #9CA3AF;
        font-size: 0.85rem;
        padding: 20px;
    }

    div.stButton > button {
        border-radius: 10px;
        font-weight: 600;
        min-height: 45px;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "canvas_key" not in st.session_state:
    st.session_state.canvas_key = 0

if "prediction" not in st.session_state:
    st.session_state.prediction = None


def clear_canvas():
    st.session_state.canvas_key += 1
    st.session_state.prediction = None


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">🔢 DigitAI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Handwritten Digit Recognition powered by Convolutional Neural Networks'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------------------------
# MODEL INFORMATION
# --------------------------------------------------

info1, info2, info3 = st.columns(3)

info1.metric("Dataset", "MNIST")
info2.metric("Test Accuracy", "99.26%")
info3.metric("Classes", "10 Digits")


st.divider()


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

left, right = st.columns([1, 1.2], gap="large")


with left:

    st.markdown(
        '<div class="section-title">✍️ Draw Your Digit</div>',
        unsafe_allow_html=True
    )

    st.caption("Draw a single digit between 0 and 9.")

    canvas_result = st_canvas(
        fill_color="rgba(0, 0, 0, 0)",
        stroke_width=15,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=280,
        width=280,
        drawing_mode="freedraw",
        return_image_data=True,
        key=f"canvas_{st.session_state.canvas_key}"
    )

    st.caption("Use your mouse to draw inside the canvas.")

    col1, col2 = st.columns(2)

    with col1:
        predict_button = st.button(
            "🔍 Predict",
            type="primary",
            use_container_width=True
        )

    with col2:
        st.button(
            "🗑️ Clear",
            on_click=clear_canvas,
            use_container_width=True
        )


# --------------------------------------------------
# PREDICTION LOGIC
# --------------------------------------------------

if predict_button:

    if (
        canvas_result.image_data is None
        or np.max(canvas_result.image_data[:, :, :3]) == 0
    ):
        st.warning("Please draw a digit first.")

    else:

        image = Image.fromarray(
            canvas_result.image_data.astype("uint8")
        ).convert("L")

        # Correct polarity for the prediction pipeline
        image = ImageOps.invert(image)

        image_buffer = BytesIO()
        image.save(image_buffer, format="PNG")
        image_buffer.seek(0)

        digit, confidence, probabilities = predict_digit(
            image_buffer
        )

        st.session_state.prediction = {
            "digit": digit,
            "confidence": confidence,
            "probabilities": probabilities
        }


# --------------------------------------------------
# RESULTS
# --------------------------------------------------

with right:

    st.markdown(
        '<div class="section-title">🎯 Recognition Results</div>',
        unsafe_allow_html=True
    )

    if st.session_state.prediction is None:

        st.info(
            "Your prediction will appear here after you draw a digit "
            "and click Predict."
        )

    else:

        result = st.session_state.prediction

        st.markdown(
            f"""
            <div class="result-card">
                <div>Predicted Digit</div>
                <div class="result-digit">{result['digit']}</div>
                <div>Confidence: {result['confidence']:.2f}%</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write("")

        st.markdown("### 📊 Class Probabilities")

        st.bar_chart(
            result["probabilities"],
            y_label="Probability (%)"
        )

        st.caption(
            "Softmax output probabilities across all ten digit classes."
        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div class="footer">
        <b>DigitAI</b> | CNN + MNIST + TensorFlow + Streamlit
        <br>
        Built as a Deep Learning project.
    </div>
    """,
    unsafe_allow_html=True
)