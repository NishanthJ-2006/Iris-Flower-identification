import base64
import os
import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "iris_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")
HERO_IMAGE_PATH = os.path.join(BASE_DIR, "website", "frontend", "hero-iris.jpg")
TARGET_NAMES = ["Setosa", "Versicolor", "Virginica"]

SPECIES_META = {
    "Setosa": {
        "full_name": "Iris Setosa",
        "latin": "Iris setosa",
        "color": "#586ba4",
        "soft_bg": "#edf0f7",
        "border": "#c9d2e8",
        "badge": "Distinctly compact petals",
        "description": (
            "Easily recognized by its short, slender petals and proportionally "
            "broad sepals. Setosa forms a cleanly separated cluster in petal space."
        ),
        "sample": (5.1, 3.5, 1.4, 0.2),
    },
    "Versicolor": {
        "full_name": "Iris Versicolor",
        "latin": "Iris versicolor",
        "color": "#7b5391",
        "soft_bg": "#f3edf7",
        "border": "#dacae4",
        "badge": "Balanced mid-size proportions",
        "description": (
            "Often called the blue flag iris, Versicolor occupies the middle range "
            "across both sepal and petal measurements, overlapping slightly with Virginica."
        ),
        "sample": (6.0, 2.9, 4.5, 1.5),
    },
    "Virginica": {
        "full_name": "Iris Virginica",
        "latin": "Iris virginica",
        "color": "#2f6b55",
        "soft_bg": "#e9f3ee",
        "border": "#c0dccf",
        "badge": "Long, wide petals & sepals",
        "description": (
            "The largest of the three species, characterized by elongated petals "
            "and broader petal widths that distinguish it from Versicolor."
        ),
        "sample": (6.9, 3.1, 5.4, 2.1),
    },
}

DEFAULTS = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2,
}

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Iris Botanical — Flower Identification",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------- LOAD MODEL & DATASET ----------------


@st.cache_resource
def load_artifacts():
    loaded = joblib.load(MODEL_PATH)
    if isinstance(loaded, tuple) and len(loaded) == 3:
        return loaded
    model = loaded
    scaler = joblib.load(SCALER_PATH) if os.path.exists(SCALER_PATH) else None
    return model, scaler, TARGET_NAMES


@st.cache_data
def load_iris_reference():
    iris = load_iris()
    feature_cols = [
        "Sepal Length",
        "Sepal Width",
        "Petal Length",
        "Petal Width",
    ]
    df = pd.DataFrame(iris.data, columns=feature_cols)
    df["Species"] = [TARGET_NAMES[i] for i in iris.target]
    return df, iris.data, iris.target, feature_cols


@st.cache_data
def get_hero_image_b64():
    if not os.path.exists(HERO_IMAGE_PATH):
        return None
    with open(HERO_IMAGE_PATH, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode("ascii")


def compute_metrics(_model, _scaler, raw_x, raw_y):
    x_tr, x_te, y_tr, y_te = train_test_split(
        raw_x, raw_y, test_size=0.2, random_state=42, stratify=raw_y
    )
    x_tr_in = _scaler.transform(x_tr) if _scaler is not None else x_tr
    x_te_in = _scaler.transform(x_te) if _scaler is not None else x_te
    train_preds = _model.predict(x_tr_in)
    test_preds = _model.predict(x_te_in)
    return {
        "train_size": len(y_tr),
        "test_size": len(y_te),
        "train_acc": float(accuracy_score(y_tr, train_preds)) * 100.0,
        "test_acc": float(accuracy_score(y_te, test_preds)) * 100.0,
        "confusion": confusion_matrix(y_te, test_preds),
    }


def map_species_label(label, target_names):
    if isinstance(label, (int, np.integer)):
        idx = int(label)
        if 0 <= idx < len(target_names):
            return str(target_names[idx]).capitalize()
        return str(idx)
    if isinstance(label, (float, np.floating)):
        idx = int(label)
        if 0 <= idx < len(target_names):
            return str(target_names[idx]).capitalize()
        return str(label)
    cleaned = str(label).strip()
    if "." in cleaned:
        cleaned = cleaned.split(".")[-1]
    if cleaned.lower().startswith("iris "):
        cleaned = cleaned[5:]
    return cleaned.capitalize()


def set_measurements(values):
    sl, sw, pl, pw = values
    st.session_state["sepal_length"] = float(sl)
    st.session_state["sepal_width"] = float(sw)
    st.session_state["petal_length"] = float(pl)
    st.session_state["petal_width"] = float(pw)


def species_svg(species_name):
    color = SPECIES_META[species_name]["color"]
    scale_map = {"Setosa": 0.72, "Versicolor": 0.90, "Virginica": 1.06}
    s = scale_map.get(species_name, 0.9)
    return (
        f'<svg viewBox="0 0 120 110" width="84" height="78" '
        f'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        f'<g transform="translate(60,58) scale({s})">'
        f'<path d="M0,0 C-10,-20 -12,-42 0,-48 C12,-42 10,-20 0,0 Z" '
        f'fill="{color}" fill-opacity="0.88"/>'
        f'<path d="M0,0 C-24,-10 -40,-24 -36,-34 C-24,-34 -10,-16 0,0 Z" '
        f'fill="{color}" fill-opacity="0.58"/>'
        f'<path d="M0,0 C24,-10 40,-24 36,-34 C24,-34 10,-16 0,0 Z" '
        f'fill="{color}" fill-opacity="0.58"/>'
        f'<path d="M0,2 C-18,6 -36,18 -30,28 C-18,30 -6,16 0,2 Z" '
        f'fill="#35684e" fill-opacity="0.45"/>'
        f'<path d="M0,2 C18,6 36,18 30,28 C18,30 6,16 0,2 Z" '
        f'fill="#35684e" fill-opacity="0.45"/>'
        f'<path d="M0,4 C-2,20 -1,36 0,46" stroke="#2c5840" '
        f'stroke-width="3" stroke-linecap="round" fill="none"/>'
        f'<circle cx="0" cy="-2" r="4" fill="#f3d98b"/>'
        f'</g></svg>'
    )


def brand_svg():
    return (
        '<svg viewBox="0 0 36 36" width="32" height="32" '
        'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        '<rect width="36" height="36" rx="10" fill="rgba(255,255,255,0.12)"/>'
        '<path d="M18 8 C13 14 13 22 18 28 C23 22 23 14 18 8 Z" '
        'fill="#cde2c9"/>'
        '<path d="M18 27 C12 24 9 19 10 14 C14 16 17 21 18 27 Z" '
        'fill="rgba(205,226,201,0.55)"/>'
        '<path d="M18 27 C24 24 27 19 26 14 C22 16 19 21 18 27 Z" '
        'fill="rgba(205,226,201,0.55)"/>'
        '</svg>'
    )


# Initialize session state cleanly
for key, val in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = val

try:
    model, scaler, target_names = load_artifacts()
    model_loaded = True
    model_error = None
except Exception as exc:
    model, scaler, target_names = None, None, TARGET_NAMES
    model_loaded = False
    model_error = str(exc)

iris_df, raw_x, raw_y, feature_cols = load_iris_reference()
metrics = (
    compute_metrics(model, scaler, raw_x, raw_y) if model_loaded else None
)

# ---------------- CUSTOM EDITORIAL CSS ----------------

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:ital,wght@0,600;0,700;1,600&display=swap');

:root {
    --forest: #153427;
    --forest-mid: #1f4f38;
    --forest-light: #2c6a4b;
    --ivory: #f5f6f0;
    --sage-soft: #e8efe4;
    --sage-border: #dce4d6;
    --ink: #1a2e25;
    --ink-muted: #5d6f64;
    --card: #ffffff;
}

.stApp {
    background:
        radial-gradient(circle at 92% 6%, rgba(168, 200, 162, 0.22), transparent 36%),
        radial-gradient(circle at 8% 85%, rgba(123, 83, 145, 0.06), transparent 38%),
        var(--ivory);
    color: var(--ink);
    font-family: 'DM Sans', 'Segoe UI', sans-serif;
}

.block-container {
    padding-top: 2rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1180px !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #10281e 0%, #173b2c 62%, #1d4936 100%);
    border-right: 1px solid rgba(255, 255, 255, 0.08);
}

[data-testid="stSidebar"] * {
    color: #f3f7f2 !important;
    font-family: 'DM Sans', 'Segoe UI', sans-serif;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(255, 255, 255, 0.14) !important;
    margin: 1.1rem 0 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] > div[role="radiogroup"] {
    gap: 0.45rem;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 12px;
    padding: 0.62rem 0.9rem !important;
    transition: all 0.2s ease;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(255, 255, 255, 0.12);
    border-color: rgba(205, 226, 201, 0.35);
}

.brand-row {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 6px;
}

.brand-title {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 24px;
    font-weight: 700;
    letter-spacing: 1px;
    line-height: 1.05;
    color: #ffffff !important;
}

.brand-sub {
    font-size: 10px;
    letter-spacing: 2.2px;
    text-transform: uppercase;
    color: rgba(205, 226, 201, 0.8) !important;
    margin-top: 2px;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(141, 211, 160, 0.16);
    border: 1px solid rgba(141, 211, 160, 0.35);
    border-radius: 999px;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 500;
    color: #d8f2de !important;
    margin-top: 8px;
}

.status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #6ee79c;
    box-shadow: 0 0 0 3px rgba(110, 231, 156, 0.22);
}

.sidebar-card {
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 14px;
    padding: 14px 15px;
    font-size: 13px;
    line-height: 1.75;
}

/* Hero Banner */
.hero-banner {
    background: linear-gradient(125deg, #133225 0%, #1d4a35 60%, #2a6247 100%);
    color: #ffffff;
    border-radius: 22px;
    padding: 26px 32px;
    box-shadow: 0 18px 42px rgba(19, 50, 37, 0.16);
    margin-bottom: 18px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 28px;
    position: relative;
    overflow: hidden;
}

.hero-banner-copy {
    flex: 1;
    min-width: 0;
}

.hero-banner-photo {
    width: 146px;
    height: 178px;
    object-fit: cover;
    border-radius: 16px;
    border: 3px solid rgba(255, 255, 255, 0.22);
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.24);
    flex-shrink: 0;
}

@media (max-width: 780px) {
    .hero-banner {
        flex-direction: column;
        align-items: flex-start;
    }
    .hero-banner-photo {
        display: none;
    }
}

.hero-eyebrow {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2.6px;
    text-transform: uppercase;
    color: #b7d9b8;
    margin-bottom: 8px;
}

.hero-heading {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 38px;
    font-weight: 700;
    line-height: 1.12;
    margin: 0 0 8px 0;
    color: #ffffff;
}

.hero-heading em {
    font-style: italic;
    color: #cfe6cb;
}

.hero-copy {
    color: rgba(239, 245, 238, 0.86);
    font-size: 15px;
    line-height: 1.55;
    max-width: 650px;
    margin: 0;
}

/* KPI Strip */
.kpi-card {
    background: var(--card);
    border: 1px solid var(--sage-border);
    border-radius: 16px;
    padding: 16px 20px;
    box-shadow: 0 6px 20px rgba(18, 45, 34, 0.045);
    margin-bottom: 14px;
}

.kpi-label {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.8px;
    text-transform: uppercase;
    color: var(--ink-muted);
    margin-bottom: 6px;
}

.kpi-value {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 27px;
    font-weight: 700;
    color: var(--forest);
    line-height: 1.1;
}

.kpi-note {
    font-size: 12px;
    color: var(--ink-muted);
    margin-top: 4px;
}

/* Panel Headers */
.panel-title {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 22px;
    font-weight: 700;
    color: var(--forest);
    margin: 4px 0 4px 0;
}

.panel-sub {
    font-size: 13px;
    color: var(--ink-muted);
    margin-bottom: 14px;
}

.section-heading {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 30px;
    font-weight: 700;
    color: var(--forest);
    margin: 0 0 6px 0;
}

.section-lead {
    color: var(--ink-muted);
    font-size: 15px;
    margin-bottom: 22px;
}

/* Result Card */
.result-panel {
    border-radius: 20px;
    padding: 24px 26px;
    box-shadow: 0 12px 32px rgba(18, 45, 34, 0.07);
    margin-bottom: 16px;
}

.result-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
}

.result-kicker {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 4px;
}

.result-species {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 34px;
    font-weight: 700;
    color: var(--forest);
    line-height: 1.08;
}

.result-badge {
    display: inline-block;
    border-radius: 999px;
    padding: 4px 12px;
    font-size: 12px;
    font-weight: 600;
    margin-top: 8px;
}

.result-desc {
    color: #3f5247;
    font-size: 14px;
    line-height: 1.6;
    margin-top: 12px;
}

.prob-wrap {
    margin-top: 18px;
    padding-top: 16px;
    border-top: 1px solid rgba(26, 46, 37, 0.09);
}

.prob-row {
    margin-bottom: 11px;
}

.prob-meta {
    display: flex;
    justify-content: space-between;
    font-size: 13px;
    font-weight: 600;
    color: var(--ink);
    margin-bottom: 5px;
}

.prob-track {
    width: 100%;
    height: 10px;
    border-radius: 999px;
    background: rgba(26, 46, 37, 0.08);
    overflow: hidden;
}

.prob-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.35s ease;
}

/* Species Guide Cards */
.species-card {
    background: var(--card);
    border: 1px solid var(--sage-border);
    border-radius: 20px;
    padding: 24px 22px;
    box-shadow: 0 10px 26px rgba(18, 45, 34, 0.05);
    height: 100%;
}

.species-card-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 10px;
    margin-bottom: 10px;
}

.species-name {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 24px;
    font-weight: 700;
    color: var(--forest);
    line-height: 1.15;
}

.species-latin {
    font-style: italic;
    font-size: 13px;
    color: var(--ink-muted);
    margin-top: 2px;
}

.range-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin-top: 14px;
}

.range-chip {
    background: var(--ivory);
    border: 1px solid var(--sage-border);
    border-radius: 10px;
    padding: 8px 10px;
}

.range-label {
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 1.1px;
    color: var(--ink-muted);
    font-weight: 700;
}

.range-val {
    font-size: 13px;
    font-weight: 700;
    color: var(--ink);
    margin-top: 2px;
}

/* Anatomy strip */
.anatomy-tip {
    background: var(--sage-soft);
    border: 1px solid var(--sage-border);
    border-radius: 14px;
    padding: 12px 15px;
    font-size: 12.5px;
    color: #365041;
    line-height: 1.55;
    margin-top: 10px;
}

/* Streamlit Buttons */
.stButton > button {
    border-radius: 11px !important;
    font-weight: 600 !important;
    font-family: 'DM Sans', 'Segoe UI', sans-serif !important;
    border: 1px solid var(--sage-border) !important;
    background: #ffffff !important;
    color: var(--forest) !important;
    transition: all 0.18s ease !important;
    min-height: 40px !important;
}

.stButton > button:hover {
    border-color: var(--forest-light) !important;
    background: var(--sage-soft) !important;
    color: var(--forest) !important;
    transform: translateY(-1px);
}

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #1a4733 0%, #2b6749 100%) !important;
    color: #ffffff !important;
    border: none !important;
    box-shadow: 0 8px 18px rgba(26, 71, 51, 0.22) !important;
}

.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #21573f 0%, #337956 100%) !important;
    color: #ffffff !important;
}

/* Bordered Streamlit Containers */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--card);
    border: 1px solid var(--sage-border) !important;
    border-radius: 20px !important;
    box-shadow: 0 10px 28px rgba(18, 45, 34, 0.05) !important;
}

/* Hide default chrome noise cleanly */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }

.app-footer {
    text-align: center;
    color: var(--ink-muted);
    font-size: 12px;
    padding: 24px 0 6px 0;
    border-top: 1px solid var(--sage-border);
    margin-top: 28px;
}

/* Slider Accent */
div[data-baseweb="slider"] [role="slider"] {
    background-color: var(--forest-mid) !important;
    border-color: #ffffff !important;
}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown(
        f"""
<div class="brand-row">
    {brand_svg()}
    <div>
        <div class="brand-title">IRIS</div>
        <div class="brand-sub">Botanical Classifier</div>
    </div>
</div>
""",
        unsafe_allow_html=True,
    )

    if model_loaded:
        n_neighbors = getattr(model, "n_neighbors", "—")
        st.markdown(
            f'<div class="status-pill"><span class="status-dot"></span>Model Ready · KNN (k={n_neighbors})</div>',
            unsafe_allow_html=True,
        )
    else:
        st.error("Model failed to load")

    st.markdown("---")
    st.markdown("### Explore")

    page = st.radio(
        "Navigation",
        ["Classify Flower", "Species Guide", "Model Insights"],
        label_visibility="collapsed",
    )

    st.markdown("---")

    test_acc_label = f"{metrics['test_acc']:.1f}%" if metrics else "—"
    scaler_label = "StandardScaler" if scaler is not None else "None"

    st.markdown(
        f"""
<div class="sidebar-card">
    <strong>Model Summary</strong><br>
    Algorithm: {type(model).__name__ if model_loaded else 'Unavailable'}<br>
    Scaling: {scaler_label}<br>
    Test Accuracy: {test_acc_label}<br>
    Dataset: 150 Iris samples
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.caption("Built with Python, scikit-learn & Streamlit")

# ---------------- PAGE 1: CLASSIFY FLOWER ----------------

if page == "Classify Flower":
    hero_b64 = get_hero_image_b64()
    hero_img_html = (
        f'<img class="hero-banner-photo" src="data:image/jpeg;base64,{hero_b64}" alt="Three Iris flower specimens">'
        if hero_b64
        else ""
    )
    st.markdown(
        f"""
<div class="hero-banner">
    <div class="hero-banner-copy">
        <div class="hero-eyebrow">Botanical Machine Learning Studio</div>
        <h1 class="hero-heading">Identify <em>Iris</em> Species with Precision</h1>
        <p class="hero-copy">
            Adjust sepal and petal measurements or pick a sample specimen below to classify
            Iris Setosa, Versicolor, or Virginica in real time with probability breakdowns.
        </p>
    </div>
    {hero_img_html}
</div>
""",
        unsafe_allow_html=True,
    )

    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(
            """
<div class="kpi-card">
    <div class="kpi-label">Flower Species</div>
    <div class="kpi-value">03 Classes</div>
    <div class="kpi-note">Setosa · Versicolor · Virginica</div>
</div>
""",
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            """
<div class="kpi-card">
    <div class="kpi-label">Input Features</div>
    <div class="kpi-value">04 Metrics</div>
    <div class="kpi-note">Sepal & petal length / width (cm)</div>
</div>
""",
            unsafe_allow_html=True,
        )
    with k3:
        acc_display = f"{metrics['test_acc']:.1f}%" if metrics else "—"
        split_note = (
            f"{metrics['test_size']} stratified test samples"
            if metrics
            else "Model not loaded"
        )
        st.markdown(
            f"""
<div class="kpi-card">
    <div class="kpi-label">Test Accuracy</div>
    <div class="kpi-value">{acc_display}</div>
    <div class="kpi-note">{split_note}</div>
</div>
""",
            unsafe_allow_html=True,
        )

    # Preset sample buttons
    st.markdown("**Try a Specimen Preset**")
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        st.button(
            "Iris Setosa",
            width="stretch",
            on_click=set_measurements,
            args=(SPECIES_META["Setosa"]["sample"],),
        )
    with p2:
        st.button(
            "Iris Versicolor",
            width="stretch",
            on_click=set_measurements,
            args=(SPECIES_META["Versicolor"]["sample"],),
        )
    with p3:
        st.button(
            "Iris Virginica",
            width="stretch",
            on_click=set_measurements,
            args=(SPECIES_META["Virginica"]["sample"],),
        )
    with p4:
        st.button(
            "Reset Default",
            width="stretch",
            on_click=set_measurements,
            args=(tuple(DEFAULTS.values()),),
        )

    st.write("")
    left_col, right_col = st.columns([1.05, 1.0], gap="large")

    with left_col:
        with st.container(border=True):
            st.markdown(
                '<div class="panel-title">Flower Measurements</div>'
                '<div class="panel-sub">Slide or fine-tune each dimension in centimeters.</div>',
                unsafe_allow_html=True,
            )

            sepal_length = st.slider(
                "Sepal Length (cm)",
                min_value=4.0,
                max_value=8.0,
                step=0.1,
                key="sepal_length",
                help="Outer leaf-like structure length (typical: 4.3 – 7.9 cm).",
            )
            sepal_width = st.slider(
                "Sepal Width (cm)",
                min_value=2.0,
                max_value=4.5,
                step=0.1,
                key="sepal_width",
                help="Outer leaf-like structure width (typical: 2.0 – 4.4 cm).",
            )
            petal_length = st.slider(
                "Petal Length (cm)",
                min_value=1.0,
                max_value=7.0,
                step=0.1,
                key="petal_length",
                help="Inner flower petal length (typical: 1.0 – 6.9 cm).",
            )
            petal_width = st.slider(
                "Petal Width (cm)",
                min_value=0.1,
                max_value=2.6,
                step=0.1,
                key="petal_width",
                help="Inner flower petal width (typical: 0.1 – 2.5 cm).",
            )

            identify_clicked = st.button(
                "Identify Flower",
                type="primary",
                width="stretch",
            )

            st.markdown(
                """
<div class="anatomy-tip">
    <strong>Quick Tip:</strong> Petal length and width carry the strongest signal
    for separating Setosa, Versicolor, and Virginica.
</div>
""",
                unsafe_allow_html=True,
            )

    with right_col:
        if not model_loaded:
            st.error("Model could not be loaded.")
            st.code(model_error)
        else:
            flower_raw = np.array([[
                sepal_length,
                sepal_width,
                petal_length,
                petal_width,
            ]])
            flower_input = (
                scaler.transform(flower_raw) if scaler is not None else flower_raw
            )

            prediction = model.predict(flower_input)[0]
            species = map_species_label(prediction, target_names)
            meta = SPECIES_META.get(species, SPECIES_META["Setosa"])

            prob_rows_html = ""
            top_confidence = None
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(flower_input)[0]
                classes = getattr(model, "classes_", [0, 1, 2])
                top_confidence = float(np.max(probs)) * 100.0
                for cls, prob in zip(classes, probs):
                    lbl = map_species_label(cls, target_names)
                    pct = float(prob) * 100.0
                    bar_color = SPECIES_META.get(lbl, meta)["color"]
                    prob_rows_html += (
                        f'<div class="prob-row">'
                        f'<div class="prob-meta"><span>Iris {lbl}</span>'
                        f'<span>{pct:.1f}%</span></div>'
                        f'<div class="prob-track">'
                        f'<div class="prob-fill" style="width:{max(pct, 1.5):.1f}%;background:{bar_color};"></div>'
                        f'</div></div>'
                    )

            conf_line = (
                f" · {top_confidence:.1f}% confidence"
                if top_confidence is not None
                else ""
            )

            st.markdown(
                f"""
<div class="result-panel" style="background:{meta['soft_bg']};border:1px solid {meta['border']};border-left:6px solid {meta['color']};">
    <div class="result-top">
        <div>
            <div class="result-kicker" style="color:{meta['color']};">Predicted Species{conf_line}</div>
            <div class="result-species">{meta['full_name']}</div>
            <span class="result-badge" style="background:#ffffff;color:{meta['color']};border:1px solid {meta['border']};">
                {meta['badge']}
            </span>
        </div>
        <div>{species_svg(species)}</div>
    </div>
    <p class="result-desc">{meta['description']}</p>
    <div class="prob-wrap">
        <div class="kpi-label" style="margin-bottom:10px;">Class Probabilities</div>
        {prob_rows_html}
    </div>
</div>
""",
                unsafe_allow_html=True,
            )

            if identify_clicked:
                st.success(f"Confirmed classification: {meta['full_name']}")

            # Live position scatter plot
            with st.container(border=True):
                st.markdown(
                    '<div class="panel-title" style="font-size:18px;">Your Specimen in Petal Space</div>'
                    '<div class="panel-sub" style="margin-bottom:8px;">Dark diamond shows your current measurements among the 150 dataset flowers.</div>',
                    unsafe_allow_html=True,
                )
                color_scale = alt.Scale(
                    domain=["Setosa", "Versicolor", "Virginica"],
                    range=["#586ba4", "#7b5391", "#2f6b55"],
                )
                base_pts = (
                    alt.Chart(iris_df)
                    .mark_circle(size=52, opacity=0.68)
                    .encode(
                        x=alt.X("Petal Length:Q", title="Petal Length (cm)"),
                        y=alt.Y("Petal Width:Q", title="Petal Width (cm)"),
                        color=alt.Color("Species:N", scale=color_scale, legend=alt.Legend(orient="bottom", title=None)),
                        tooltip=["Species", "Sepal Length", "Sepal Width", "Petal Length", "Petal Width"],
                    )
                )
                user_df = pd.DataFrame([{
                    "Petal Length": petal_length,
                    "Petal Width": petal_width,
                    "Label": f"Your Input ({meta['full_name']})",
                }])
                user_pt = (
                    alt.Chart(user_df)
                    .mark_point(
                        shape="diamond",
                        size=260,
                        filled=True,
                        color="#10281e",
                        stroke="#ffffff",
                        strokeWidth=2,
                    )
                    .encode(
                        x="Petal Length:Q",
                        y="Petal Width:Q",
                        tooltip=["Label", "Petal Length", "Petal Width"],
                    )
                )
                chart = (base_pts + user_pt).properties(height=230).configure_view(
                    strokeWidth=0
                ).configure(background="transparent")
                st.altair_chart(chart, width="stretch")

# ---------------- PAGE 2: SPECIES GUIDE ----------------

elif page == "Species Guide":
    st.markdown(
        '<h1 class="section-heading">Iris Species Field Guide</h1>'
        '<p class="section-lead">Compare typical botanical measurement ranges across the three species in the Iris dataset.</p>',
        unsafe_allow_html=True,
    )

    cols = st.columns(3, gap="medium")
    for col, sp_name in zip(cols, TARGET_NAMES):
        sp_df = iris_df[iris_df["Species"] == sp_name]
        meta = SPECIES_META[sp_name]
        sl_min, sl_max = sp_df["Sepal Length"].min(), sp_df["Sepal Length"].max()
        sw_min, sw_max = sp_df["Sepal Width"].min(), sp_df["Sepal Width"].max()
        pl_min, pl_max = sp_df["Petal Length"].min(), sp_df["Petal Length"].max()
        pw_min, pw_max = sp_df["Petal Width"].min(), sp_df["Petal Width"].max()

        with col:
            st.markdown(
                f"""
<div class="species-card" style="border-top:5px solid {meta['color']};">
    <div class="species-card-head">
        <div>
            <div class="species-name">{meta['full_name']}</div>
            <div class="species-latin">{meta['latin']}</div>
        </div>
        <div>{species_svg(sp_name)}</div>
    </div>
    <p style="font-size:13.5px;color:#4a5d52;line-height:1.6;margin:8px 0 0 0;">
        {meta['description']}
    </p>
    <div class="range-grid">
        <div class="range-chip">
            <div class="range-label">Sepal Length</div>
            <div class="range-val">{sl_min:.1f} – {sl_max:.1f} cm</div>
        </div>
        <div class="range-chip">
            <div class="range-label">Sepal Width</div>
            <div class="range-val">{sw_min:.1f} – {sw_max:.1f} cm</div>
        </div>
        <div class="range-chip">
            <div class="range-label">Petal Length</div>
            <div class="range-val">{pl_min:.1f} – {pl_max:.1f} cm</div>
        </div>
        <div class="range-chip">
            <div class="range-label">Petal Width</div>
            <div class="range-val">{pw_min:.1f} – {pw_max:.1f} cm</div>
        </div>
    </div>
</div>
""",
                unsafe_allow_html=True,
            )

    st.write("")
    with st.container(border=True):
        st.markdown(
            '<div class="panel-title">Interactive Feature Explorer</div>'
            '<div class="panel-sub">Select any two measurements to visualize how the three species separate.</div>',
            unsafe_allow_html=True,
        )
        ax1, ax2 = st.columns(2)
        with ax1:
            x_feat = st.selectbox("X-Axis Feature", feature_cols, index=2)
        with ax2:
            y_feat = st.selectbox("Y-Axis Feature", feature_cols, index=3)

        color_scale = alt.Scale(
            domain=["Setosa", "Versicolor", "Virginica"],
            range=["#586ba4", "#7b5391", "#2f6b55"],
        )
        explore_chart = (
            alt.Chart(iris_df)
            .mark_circle(size=78, opacity=0.78)
            .encode(
                x=alt.X(f"{x_feat}:Q", title=f"{x_feat} (cm)"),
                y=alt.Y(f"{y_feat}:Q", title=f"{y_feat} (cm)"),
                color=alt.Color("Species:N", scale=color_scale, legend=alt.Legend(orient="top", title=None)),
                tooltip=["Species"] + feature_cols,
            )
            .properties(height=340)
            .configure_view(strokeWidth=0)
            .configure(background="transparent")
        )
        st.altair_chart(explore_chart, width="stretch")

    with st.container(border=True):
        st.markdown(
            '<div class="panel-title">Average Measurements by Species (cm)</div>',
            unsafe_allow_html=True,
        )
        summary_df = iris_df.groupby("Species")[feature_cols].mean().round(2).reset_index()
        st.dataframe(summary_df, width="stretch", hide_index=True)

# ---------------- PAGE 3: MODEL INSIGHTS ----------------

elif page == "Model Insights":
    st.markdown(
        '<h1 class="section-heading">Model Insights & Diagnostics</h1>'
        '<p class="section-lead">Inspect the loaded K-Nearest Neighbors classifier, scaling pipeline, and evaluation metrics.</p>',
        unsafe_allow_html=True,
    )

    if not model_loaded:
        st.error("Trained model could not be loaded.")
        st.code(model_error)
    else:
        c1, c2, c3, c4 = st.columns(4)
        cards = [
            ("Model Class", type(model).__name__.replace("Classifier", ""), "scikit-learn estimator"),
            ("Neighbors (k)", str(getattr(model, "n_neighbors", "—")), "Uniform distance vote"),
            ("Train Accuracy", f"{metrics['train_acc']:.1f}%", f"{metrics['train_size']} training samples"),
            ("Test Accuracy", f"{metrics['test_acc']:.1f}%", f"{metrics['test_size']} stratified test samples"),
        ]
        for col, (lbl, val, note) in zip((c1, c2, c3, c4), cards):
            with col:
                st.markdown(
                    f"""
<div class="kpi-card">
    <div class="kpi-label">{lbl}</div>
    <div class="kpi-value" style="font-size:24px;">{val}</div>
    <div class="kpi-note">{note}</div>
</div>
""",
                    unsafe_allow_html=True,
                )

        m1, m2 = st.columns([1.05, 1.0], gap="large")
        with m1:
            with st.container(border=True):
                st.markdown(
                    '<div class="panel-title">Test Set Confusion Matrix</div>'
                    '<div class="panel-sub">Predictions vs true labels across the 30-sample stratified holdout split.</div>',
                    unsafe_allow_html=True,
                )
                cm = metrics["confusion"]
                cm_rows = []
                for i, actual in enumerate(TARGET_NAMES):
                    for j, predicted in enumerate(TARGET_NAMES):
                        cm_rows.append({
                            "Actual": actual,
                            "Predicted": predicted,
                            "Count": int(cm[i, j]),
                        })
                cm_df = pd.DataFrame(cm_rows)
                base_cm = alt.Chart(cm_df).encode(
                    x=alt.X("Predicted:N", sort=TARGET_NAMES, title="Predicted Species"),
                    y=alt.Y("Actual:N", sort=TARGET_NAMES, title="Actual Species"),
                )
                rects = base_cm.mark_rect(cornerRadius=6).encode(
                    color=alt.Color(
                        "Count:Q",
                        scale=alt.Scale(range=["#edf2ea", "#1f4f38"]),
                        legend=None,
                    ),
                    tooltip=["Actual", "Predicted", "Count"],
                )
                labels = base_cm.mark_text(fontSize=18, fontWeight="bold").encode(
                    text="Count:Q",
                    color=alt.condition(
                        alt.datum.Count > 4,
                        alt.value("#ffffff"),
                        alt.value("#1a2e25"),
                    ),
                )
                cm_chart = (rects + labels).properties(height=280).configure_view(
                    strokeWidth=0
                ).configure(background="transparent")
                st.altair_chart(cm_chart, width="stretch")

        with m2:
            with st.container(border=True):
                st.markdown(
                    '<div class="panel-title">Current Input Scaling Preview</div>'
                    '<div class="panel-sub">Raw centimeter measurements vs standardized values fed into KNN.</div>',
                    unsafe_allow_html=True,
                )
                current_raw = np.array([[
                    st.session_state["sepal_length"],
                    st.session_state["sepal_width"],
                    st.session_state["petal_length"],
                    st.session_state["petal_width"],
                ]])
                if scaler is not None:
                    scaled = scaler.transform(current_raw)[0]
                    scale_df = pd.DataFrame({
                        "Feature": feature_cols,
                        "Raw (cm)": np.round(current_raw[0], 2),
                        "Scaled (z-score)": np.round(scaled, 3),
                        "Train Mean": np.round(scaler.mean_, 2),
                    })
                else:
                    scale_df = pd.DataFrame({
                        "Feature": feature_cols,
                        "Raw (cm)": np.round(current_raw[0], 2),
                    })
                st.dataframe(scale_df, width="stretch", hide_index=True)

                st.markdown(
                    f"""
<div class="anatomy-tip" style="margin-top:16px;">
    <strong>Artifact Status:</strong> Loaded <code>iris_model.pkl</code>
    {"and <code>scaler.pkl</code>" if scaler is not None else "(no separate scaler)"}.
    Supports probability estimation:
    <strong>{"Yes" if hasattr(model, "predict_proba") else "No"}</strong>.
</div>
""",
                    unsafe_allow_html=True,
                )

# ---------------- FOOTER ----------------

st.markdown(
    """
<div class="app-footer">
    IRIS BOTANICAL &nbsp;·&nbsp; Machine Learning Flower Identification System
</div>
""",
    unsafe_allow_html=True,
)
