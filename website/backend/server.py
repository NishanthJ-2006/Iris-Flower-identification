from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import os

app = Flask(__name__)

# Allow the website to communicate with the API
CORS(app)

# Locate the original project folder
BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

# Load existing trained model
model = joblib.load(
    os.path.join(BASE_DIR, "iris_model.pkl")
)

# Load existing scaler if available
scaler_path = os.path.join(BASE_DIR, "scaler.pkl")

scaler = None

if os.path.exists(scaler_path):
    scaler = joblib.load(scaler_path)


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Iris Flower Prediction API is running"
    })


@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json()

        features = [
            float(data["sepal_length"]),
            float(data["sepal_width"]),
            float(data["petal_length"]),
            float(data["petal_width"])
        ]

        if any(v <= 0 or v > 20 for v in features):
            return jsonify({
                "error": "Measurements must be positive numbers between 0.1 and 20 cm."
            }), 400

        input_data = np.array([features])

        if scaler is not None:
            input_data = scaler.transform(input_data)

        prediction = model.predict(input_data)[0]

        species_mapping = {
            0: "Iris Setosa",
            1: "Iris Versicolor",
            2: "Iris Virginica"
        }

        def map_label(label):
            if isinstance(label, (int, np.integer)):
                return species_mapping.get(int(label), str(label))
            return str(label)

        species = map_label(prediction)
        species_key = species.lower().replace("iris ", "").strip()

        response_payload = {
            "prediction": species,
            "species_key": species_key
        }

        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(input_data)[0]
            classes = getattr(model, "classes_", [0, 1, 2])
            prob_map = {
                map_label(cls): round(float(p) * 100.0, 2)
                for cls, p in zip(classes, probs)
            }
            response_payload["probabilities"] = prob_map
            response_payload["confidence"] = round(float(np.max(probs)) * 100.0, 2)

        return jsonify(response_payload)

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 400


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )