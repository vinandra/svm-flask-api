import logging
from typing import Any, Dict, Optional

import joblib
from flask import Flask, jsonify, request

from config import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    QUESTION_MODEL_PATH,
    QUESTION_TFIDF_PATH,
    SENTIMENT_MODEL_PATH,
    SENTIMENT_TFIDF_PATH,
)
from preprocessing.data_cleaning import clean_text, is_invalid
from preprocessing.text_preprocessing import preprocess_text
from utils.label_utils import LabelResolver


class ModelBundle:
    """Load and hold models/vectorizers so they are created once."""

    def __init__(self):
        self.question_vectorizer = joblib.load(QUESTION_TFIDF_PATH)
        self.question_model = joblib.load(QUESTION_MODEL_PATH)

        self.sentiment_vectorizer = joblib.load(SENTIMENT_TFIDF_PATH)
        self.sentiment_model = joblib.load(SENTIMENT_MODEL_PATH)

    def question_score(self, vector, predicted_label) -> Optional[float]:
        """Return the decision_function score for the predicted label if available."""
        try:
            scores = self.question_model.decision_function(vector)
            if scores.ndim == 1:
                return float(scores[0])
            classes = list(self.question_model.classes_)
            if predicted_label in classes:
                class_idx = classes.index(predicted_label)
                return float(scores[0][class_idx])
        except Exception:
            logging.exception("Failed to compute SVM score")
        return None


app = Flask(__name__)
models = ModelBundle()
label_resolver = LabelResolver()


@app.route("/health", methods=["GET"])
def healthcheck():
    return jsonify({"status": "ok"}), 200


@app.route("/predict", methods=["POST"])
def predict():
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    input_id = payload.get("id")
    raw_text = payload.get("saran")

    if is_invalid(raw_text):
        response = {
            "id": input_id,
            "Label": "Labeling Lanjut",
            "departemen": "Labeling Lanjut",
            "subLabel": "Lainnya",
            "subSubLabel": "Lainnya",
            "sentimen": "tidak diketahui",
            "SVMKlasifikasiScore": None,
        }
        return jsonify(response), 200

    cleaned_text = clean_text(raw_text)
    if not cleaned_text:
        response = {
            "id": input_id,
            "Label": "Labeling Lanjut",
            "departemen": "Labeling Lanjut",
            "subLabel": "Lainnya",
            "subSubLabel": "Lainnya",
            "sentimen": "tidak diketahui",
            "SVMKlasifikasiScore": None,
        }
        return jsonify(response), 200
    preprocessed_text = preprocess_text(cleaned_text)

    # Klasifikasi kategori utama
    q_vector = models.question_vectorizer.transform([preprocessed_text])
    q_pred = models.question_model.predict(q_vector)[0]
    q_score = models.question_score(q_vector, q_pred)
    label_name = label_resolver.label_from_index(q_pred)
    departemen = label_resolver.departemen_for_label(label_name)
    sub_label, sub_sub_label = label_resolver.detect_sub_labels(label_name, cleaned_text)

    # Analisis sentimen
    s_vector = models.sentiment_vectorizer.transform([preprocessed_text])
    s_pred = models.sentiment_model.predict(s_vector)[0]
    sentiment_label = label_resolver.decode_sentiment(s_pred)

    response = {
        "id": input_id,
        "Label": label_name,
        "departemen": departemen,
        "subLabel": sub_label if sub_label else "Lainnya",
        "subSubLabel": sub_sub_label if sub_sub_label else "Lainnya",
        "sentimen": sentiment_label.capitalize(),
        "SVMKlasifikasiScore": q_score,
    }
    return jsonify(response), 200


if __name__ == "__main__":
    app.run(host=DEFAULT_HOST, port=DEFAULT_PORT)
