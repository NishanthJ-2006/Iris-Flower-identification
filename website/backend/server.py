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

        input_data = np.array([features])

        if scaler is not None:
            input_data = scaler.transform(input_data)

        prediction = model.predict(input_data)[0]

        species_mapping = {
            0: "Iris Setosa",
            1: "Iris Versicolor",
            2: "Iris Virginica"
        }

        if isinstance(prediction, (int, np.integer)):
            species = species_mapping.get(
                int(prediction), str(prediction)
            )
        else:
            species = str(prediction)

        return jsonify({
            "prediction": species
        })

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