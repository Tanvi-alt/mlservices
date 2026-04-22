from flask import Flask, request, jsonify
import joblib
import os
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

model = joblib.load("trained_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    text = request.json["text"]

    # Apply same preprocessing if you used it during training
    vectorized_text = vectorizer.transform([text])

    prediction = model.predict(vectorized_text)[0]
    confidence = model.predict_proba(vectorized_text)[0].max()

    return jsonify({
        "prediction": "Positive" if prediction == 1 else "Negative",
        "confidence": round(float(confidence) * 100, 2)
    })

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)