import streamlit as st
import numpy as np
import joblib
import os
import pandas as pd

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Iris | Flower Classification",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- LOAD ML MODEL ----------------

MODEL_PATH = "iris_model.pkl"
SCALER_PATH = "scaler.pkl"

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)

    scaler = None
    if os.path.exists(SCALER_PATH):
        scaler = joblib.load(SCALER_PATH)

    return model, scaler

try:
    model, scaler = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    model_error = str(e)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

.stApp {
    background: #f6f8f3;
    color: #263b32;
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stSidebar"] {
    background: #183b2d;
}

[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

.main-title {
    font-family: 'Playfair Display', serif;
    font-size: 42px;
    font-weight: 700;
    color: #204c38;
    margin-bottom: 5px;
}

.subtitle {
    color: #758477;
    font-size: 15px;
    margin-bottom: 28px;
}

.section-title {
    color: #204c38;
    font-size: 22px;
    font-weight: 700;
    margin-top: 20px;
}

.info-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #e5ebe2;
    box-shadow: 0 3px 12px rgba(30,60,40,0.04);
    min-height: 115px;
}

.card-label {
    font-size: 13px;
    color: #829083;
    margin-bottom: 10px;
}

.card-value {
    font-size: 25px;
    font-weight: 700;
    color: #24543b;
}

.result-card {
    background: #e8f2e9;
    border-left: 5px solid #377a50;
    border-radius: 12px;
    padding: 25px;
    margin-top: 20px;
}

.result-name {
    color: #204c38;
    font-family: 'Playfair Display', serif;
    font-size: 30px;
    font-weight: 700;
}

.stButton > button {
    background: #285c40;
    color: white;
    border: none;
    border-radius: 9px;
    height: 45px;
    font-weight: 600;
    width: 100%;
}

.stButton > button:hover {
    background: #397950;
    color: white;
    border: none;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e5ebe2;
    padding: 15px;
    border-radius: 12px;
}

.footer {
    text-align: center;
    color: #89958a;
    font-size: 12px;
    padding: 25px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("# 🌿 IRIS")
    st.caption("FLOWER CLASSIFICATION SYSTEM")

    st.markdown("---")

    st.markdown("### Navigation")

    page = st.radio(
        "Choose page",
        ["Dashboard", "About Iris", "Model Information"],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("### Project Details")
    st.write("Machine Learning")
    st.write("Classification Model")
    st.write("Python + Streamlit")

    st.markdown("---")
    st.caption("Iris Flower Identification")

# ---------------- DASHBOARD PAGE ----------------

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Iris Flower Identification</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Explore flower measurements and identify the Iris species using machine learning.</div>',
        unsafe_allow_html=True
    )

    # Top cards

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="info-card">
            <div class="card-label">DATASET</div>
            <div class="card-value">Iris Dataset</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="info-card">
            <div class="card-label">FLOWER SPECIES</div>
            <div class="card-value">03 Species</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="info-card">
            <div class="card-label">MODEL TYPE</div>
            <div class="card-value">Classification</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Flower Measurements</div>',
        unsafe_allow_html=True
    )

    st.write("Enter the four measurements in centimeters.")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            sepal_length = st.number_input(
                "Sepal Length (cm)",
                min_value=0.1,
                max_value=10.0,
                value=5.1,
                step=0.1
            )

            sepal_width = st.number_input(
                "Sepal Width (cm)",
                min_value=0.1,
                max_value=10.0,
                value=3.5,
                step=0.1
            )

        with col2:
            petal_length = st.number_input(
                "Petal Length (cm)",
                min_value=0.1,
                max_value=10.0,
                value=1.4,
                step=0.1
            )

            petal_width = st.number_input(
                "Petal Width (cm)",
                min_value=0.1,
                max_value=10.0,
                value=0.2,
                step=0.1
            )

        predict_button = st.form_submit_button(
            "Identify Flower"
        )

    # ---------------- PREDICTION ----------------

    if predict_button:

        if not model_loaded:
            st.error(
                "Model could not be loaded. Check your model filename."
            )
            st.code(model_error)

        else:
            try:
                input_data = np.array([[
                    sepal_length,
                    sepal_width,
                    petal_length,
                    petal_width
                ]])

                # Apply scaler only if separately saved
                if scaler is not None:
                    input_data = scaler.transform(input_data)

                prediction = model.predict(input_data)[0]

                # Convert numerical labels into species names
                species_mapping = {
                    0: "Setosa",
                    1: "Versicolor",
                    2: "Virginica"
                }

                if isinstance(prediction, (int, np.integer)):
                    species = species_mapping.get(
                        int(prediction), str(prediction)
                    )
                elif isinstance(prediction, (float, np.floating)):
                    species = species_mapping.get(
                        int(prediction), str(prediction)
                    )
                else:
                    species = str(prediction).split(".")[-1]

                st.markdown(f"""
                <div class="result-card">
                    <div style="font-size:14px;color:#65816b;">
                        PREDICTION RESULT
                    </div>
                    <div class="result-name">
                        {species}
                    </div>
                    <div style="color:#65816b;">
                        Your flower has been classified successfully.
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Prediction probabilities
                if hasattr(model, "predict_proba"):

                    probabilities = model.predict_proba(input_data)[0]

                    if hasattr(model, "classes_"):
                        labels = []

                        for label in model.classes_:
                            if isinstance(label, (int, np.integer)):
                                labels.append(
                                    species_mapping.get(int(label), str(label))
                                )
                            else:
                                labels.append(str(label).split(".")[-1])

                        chart_data = pd.DataFrame({
                            "Species": labels,
                            "Probability (%)": probabilities * 100
                        })

                        st.markdown(
                            '<div class="section-title">Prediction Analysis</div>',
                            unsafe_allow_html=True
                        )

                        st.bar_chart(
                            chart_data.set_index("Species"),
                            y="Probability (%)"
                        )

                        st.dataframe(
                            chart_data.style.format({
                                "Probability (%)": "{:.2f}%"
                            }),
                            use_container_width=True,
                            hide_index=True
                        )

            except Exception as e:
                st.error(f"Prediction error: {e}")

# ---------------- ABOUT IRIS PAGE ----------------

elif page == "About Iris":

    st.markdown(
        '<div class="main-title">About Iris Flowers</div>',
        unsafe_allow_html=True
    )

    st.write(
        "The Iris dataset is a popular dataset used for "
        "machine learning classification."
    )

    st.markdown("### Three Iris Species")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### Setosa")
        st.write("One of the three species in the Iris dataset.")

    with col2:
        st.markdown("#### Versicolor")
        st.write("Another species identified through flower measurements.")

    with col3:
        st.markdown("#### Virginica")
        st.write("The third species in the classification dataset.")

    st.markdown("### Measurements Used")

    st.write("""
    - Sepal Length
    - Sepal Width
    - Petal Length
    - Petal Width
    """)

# ---------------- MODEL INFORMATION PAGE ----------------

elif page == "Model Information":

    st.markdown(
        '<div class="main-title">Model Information</div>',
        unsafe_allow_html=True
    )

    st.write("Details about the trained machine learning model.")

    if model_loaded:

        st.success("Trained model loaded successfully.")

        st.write("Model class:", type(model).__name__)

        st.write(
            "Separate scaler:",
            "Available" if scaler is not None else "Not used / not found"
        )

        st.write(
            "Probability support:",
            "Available" if hasattr(model, "predict_proba")
            else "Not available"
        )

    else:
        st.error("Trained model not loaded.")
        st.code(model_error)

    st.info(
        "This application uses your saved model for predictions. "
        "It does not train a new model."
    )

# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    IRIS FLOWER IDENTIFICATION SYSTEM |
    Machine Learning Project
</div>
""", unsafe_allow_html=True)