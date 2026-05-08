from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pickle
import numpy as np
import os

app = Flask(__name__)
CORS(app)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "diabetes_model.pkl")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

GENDER_MAP = {"male": 1, "female": 0, "other": 0}

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)

        gender          = GENDER_MAP.get(data["gender"].lower(), 0)
        heart_disease   = int(data["heart_disease"])       # 0 or 1
        bmi             = float(data["bmi"])
        hba1c           = float(data["hba1c_level"])
        blood_glucose   = float(data["blood_glucose_level"])

        features = np.array([[gender, heart_disease, bmi, hba1c, blood_glucose]])
        prediction = int(model.predict(features)[0])
        proba      = model.predict_proba(features)[0]

        return jsonify({
            "prediction": prediction,
            "label": "Diabetic" if prediction == 1 else "Non-Diabetic",
            "confidence": round(float(max(proba)) * 100, 1),
            "risk_score": round(float(proba[1]) * 100, 1)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": "AdaBoostClassifier"})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)