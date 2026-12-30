# Iris Flower Identification

A simple machine learning project that identifies three types of Iris flowers from four basic size measurements.

It comes with **two ways to use it**:
- A **Streamlit Dashboard** (`app.py`) with sliders, charts, a species guide, and model info.
- A **Web App** (`website/frontend/`) with a **Flask API** (`website/backend/server.py`). On GitHub Pages, the exact same model also runs right inside the browser, so no server is needed.

[![CI](https://github.com/NishanthJ-2006/Iris-Flower-identification/actions/workflows/ci.yml/badge.svg)](https://github.com/NishanthJ-2006/Iris-Flower-identification/actions/workflows/ci.yml)
[![Live Site](https://img.shields.io/badge/Live%20Site-GitHub%20Pages-1f4f38)](https://nishanthj-2006.github.io/Iris-Flower-identification/)
![Python](https://img.shields.io/badge/Python-3.13%2B-3776AB)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B)
![Flask](https://img.shields.io/badge/Flask-API-133225)

<p align="center">
  <img src="website/frontend/hero-iris.jpg" alt="Three Iris flowers: Setosa, Versicolor, and Virginica" width="420">
</p>

## Live Demo

- **Web App (GitHub Pages):** https://nishanthj-2006.github.io/Iris-Flower-identification/
- **GitHub Repository:** https://github.com/NishanthJ-2006/Iris-Flower-identification

---

## About This Project

The Iris flower has three similar-looking types: **Setosa**, **Versicolor**, and **Virginica**. This project uses a trained machine learning model (**K-Nearest Neighbors**) to guess the right flower type using just four measurements in centimeters.

Along with the prediction, it shows **how sure the model is** (probability bars for all three flowers), sample buttons you can click right away, and simple charts so the data is easy to understand.

---

## What It Can Do

- **Instant Predictions:** Enter sepal and petal sizes to get the flower name and confidence score.
- **One-Click Sample Buttons:** Try typical Setosa, Versicolor, or Virginica values without typing.
- **Easy Sliders:** Smooth sliders paired with number inputs for all four measurements.
- **Clear Probability Bars:** See the percentage score for each of the three flower types.
- **Species Field Guide:** Compare typical size ranges and explore how the flowers separate on interactive charts (in the Streamlit app).
- **Model Insights:** View accuracy, a test confusion matrix heatmap, and how inputs are scaled before prediction.
- **Works Offline on GitHub Pages:** The website uses a small exported copy of the trained model (`model-data.js`) so predictions work even without a backend server.
- **Automated Checks:** GitHub Actions tests the Python syntax, Streamlit pages, and Flask API on every push.

---

## How It Works

```mermaid
flowchart LR
    A["4 Flower Measurements (cm)"] --> B["StandardScaler (scaler.pkl)"]
    B --> C["KNN Model, k = 5 (iris_model.pkl)"]
    C --> D["Predicted Species + Probabilities"]
```

1. You enter **sepal length**, **sepal width**, **petal length**, and **petal width** in centimeters.
2. **StandardScaler** adjusts all four numbers to the same scale so bigger numbers do not overpower smaller ones.
3. **KNN (`k = 5`)** finds the 5 closest known flowers from the training data and picks the most common type among them.
4. The app displays the predicted flower name along with each flower's vote share as a percentage.

---

## Dataset Details

This project uses the classic **Iris dataset** from `scikit-learn` (150 flowers total, 50 of each type).

| Flower Type | Count | Sepal Length (cm) | Sepal Width (cm) | Petal Length (cm) | Petal Width (cm) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Iris Setosa** | 50 | 4.3 – 5.8 | 2.3 – 4.4 | 1.0 – 1.9 | 0.1 – 0.6 |
| **Iris Versicolor** | 50 | 4.9 – 7.0 | 2.0 – 3.4 | 3.0 – 5.1 | 1.0 – 1.8 |
| **Iris Virginica** | 50 | 4.9 – 7.9 | 2.2 – 3.8 | 4.5 – 6.9 | 1.4 – 2.5 |

**Why petal size helps most:** Setosa has very short, narrow petals, which makes it easy to spot right away. Versicolor and Virginica are closer in size, but Virginica usually has longer and wider petals.

---

## Model Details

| Setting | Value |
| :--- | :--- |
| **Algorithm** | `KNeighborsClassifier` (KNN) |
| **Neighbors (`k`)** | `5` |
| **Weights** | `uniform` (each neighbor gets 1 equal vote) |
| **Distance Metric** | Euclidean (`minkowski`, `p = 2`) |
| **Feature Scaling** | `StandardScaler` (`scaler.pkl`) |
| **Train / Test Split** | 80% / 20% stratified (`random_state = 42`) |

---

## Model Results

| Metric | Score |
| :--- | :---: |
| **Training Samples** | 120 |
| **Test Samples** | 30 |
| **Training Accuracy** | 97.5% |
| **Test Accuracy** | **93.3%** |

**Test Set Confusion Matrix (30 flowers):**

| Actual \ Predicted | Setosa | Versicolor | Virginica |
| :--- | :---: | :---: | :---: |
| **Setosa** | 10 | 0 | 0 |
| **Versicolor** | 0 | 10 | 0 |
| **Virginica** | 0 | 2 | 8 |

All Setosa and Versicolor test flowers were predicted correctly. Only 2 Virginica flowers were predicted as Versicolor, which happens because their measurements overlap slightly.

---

## Tools Used

- **Machine Learning:** Python, scikit-learn, NumPy, pandas, joblib
- **Streamlit Dashboard:** Streamlit, Altair, Pillow
- **Website Frontend:** HTML, CSS, JavaScript (with in-browser KNN via `model-data.js`)
- **Backend API:** Flask, Flask-CORS, Gunicorn
- **Hosting & Checks:** GitHub Pages, GitHub Actions

---

## Project Folders

```text
Iris-Flower-identification/
├── .github/
│   └── workflows/
│       └── ci.yml                  # Automatic checks on push/PR
├── website/
│   ├── backend/
│   │   ├── server.py               # Flask prediction API
│   │   └── requirements.txt        # Backend packages
│   └── frontend/
│       ├── index.html              # Web app page
│       ├── style.css               # Botanical styling
│       ├── script.js               # Sliders, presets, API + browser KNN
│       ├── model-data.js           # Exported KNN + scaler data (5.2 KB)
│       └── hero-iris.jpg           # Hero image of all three Iris flowers
├── app.py                          # Streamlit dashboard (3 pages)
├── index.html                      # Redirects GitHub Pages root to website/frontend/
├── iris_model.pkl                  # Saved KNN model
├── scaler.pkl                      # Saved StandardScaler
├── requirements.txt                # Streamlit app packages
├── .nojekyll                       # Serves static files as-is on GitHub Pages
└── .gitignore                      # Keeps local caches and .venv out of Git
```

---

## Flask API Endpoints

When you run `website/backend/server.py`, the API runs on `http://localhost:5000`.

| Method | Endpoint | What It Does |
| :--- | :--- | :--- |
| `GET` | `/` | Checks that the API is running |
| `POST` | `/predict` | Predicts the flower type and probabilities |

**Example request body:**

```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

**Example response:**

```json
{
  "prediction": "Iris Setosa",
  "species_key": "setosa",
  "confidence": 100.0,
  "probabilities": {
    "Iris Setosa": 100.0,
    "Iris Versicolor": 0.0,
    "Iris Virginica": 0.0
  }
}
```

---

## How to Run on Your Computer

### 1. Download the project

```powershell
git clone https://github.com/NishanthJ-2006/Iris-Flower-identification.git
cd Iris-Flower-identification
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Run the Streamlit Dashboard

```powershell
pip install -r requirements.txt
streamlit run app.py
```

Open the local link shown in the terminal (usually `http://localhost:8501`).

### 4. Run the Website + Flask API

In one terminal (start the backend API):

```powershell
pip install -r website\backend\requirements.txt
python website\backend\server.py
```

In a second terminal (serve the frontend):

```powershell
python -m http.server 8000 --directory website\frontend
```

Then open `http://localhost:8000` in your browser. *(Even if the Flask server is stopped, the website still predicts using `model-data.js`.)*

---

## Automated Checks

Every push or pull request to `main` runs `.github/workflows/ci.yml`, which:
1. Installs the project packages on Python `3.13`.
2. Checks `app.py` and `website/backend/server.py` for syntax errors.
3. Tests all 3 Streamlit pages and all 4 preset buttons using `AppTest`.
4. Tests the Flask API (`GET /` and `POST /predict`) for Setosa, Versicolor, and Virginica.

---

## Future Ideas

- Host the Streamlit dashboard online on **Streamlit Community Cloud** (`share.streamlit.io`).
- Compare KNN with other simple models like Decision Tree or Random Forest.
- Add real photos for each individual flower species in the field guide.
- Let users download or save their past predictions.

---

## Author

Built by **Nishanth J** as a hands-on machine learning project for Iris flower classification.
