from flask import Flask, request, jsonify
import sys
import os

# Allow api to access src folder
sys.path.append(os.path.abspath("../src"))

from preprocess import clean_text
from feature_engineering import compute_fit_score

app = Flask(__name__)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    resume = clean_text(data["resume"])
    job = clean_text(data["job"])

    score, _ = compute_fit_score(resume, job)

    verdict = (
        "Strong Match" if score >= 70 else
        "Moderate Match" if score >= 40 else
        "Low Match"
    )

    return jsonify({
        "fit_score": score,
        "verdict": verdict
    })

if __name__ == "__main__":
    app.run(port=5001, debug=True)

