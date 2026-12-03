import os

import joblib
from flask import Flask, jsonify, render_template, request

from train_model import MODEL_PATH, train

app = Flask(__name__)

# Load the model, training it first if it doesn't exist yet
model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else train()


def classify(text):
    proba = model.predict_proba([text])[0]
    spam_prob = float(proba[1])
    # Words that pushed the score toward spam (for a simple explanation)
    vec = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]
    terms = vec.get_feature_names_out()
    row = vec.transform([text])
    log_ratio = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    hits = sorted(((terms[i], row[0, i] * log_ratio[i]) for i in row.nonzero()[1]),
                  key=lambda x: x[1], reverse=True)
    spam_words = [w for w, s in hits if s > 0][:6]
    return {
        "label": "spam" if spam_prob >= 0.5 else "ham",
        "spam_probability": round(spam_prob * 100, 1),
        "spam_words": spam_words,
    }


@app.route("/", methods=["GET", "POST"])
def index():
    result, text = None, ""
    error = None
    if request.method == "POST":
        text = request.form.get("email_text", "").strip()
        if text:
            result = classify(text)
        else:
            error = "Paste the email text first."
    return render_template("index.html", result=result, text=text, error=error)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Field 'text' is required."}), 400
    return jsonify(classify(text))


if __name__ == "__main__":
    app.run(debug=True)
