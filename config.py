from pathlib import Path

# Base directory of the project
BASE_DIR = Path(__file__).resolve().parent

# Resource paths
SLANG_LEXICON_PATH = BASE_DIR / "resources" / "Colloquial_Indonesian_Lexicon.txt"
LABELS_JSON_PATH = BASE_DIR / "resources" / "labels.json"
TESAURUS_PATH = BASE_DIR / "resources" / "tesaurus.json"
ADDITIONAL_SYNONYM_PATH = BASE_DIR / "resources" / "additional_synonyms.json"

# Model paths
QUESTION_TFIDF_PATH = BASE_DIR / "models" / "tfidf_question_vectorizer.pkl"
QUESTION_MODEL_PATH = BASE_DIR / "models" / "svm_question_classifier.pkl"
QUESTION_LABEL_MAPPING_PATH = BASE_DIR / "models" / "label_mapping_question.pkl"

SENTIMENT_TFIDF_PATH = BASE_DIR / "models" / "tfidf_sentiment_vectorizer.pkl"
SENTIMENT_MODEL_PATH = BASE_DIR / "models" / "svm_sentiment.pkl"
SENTIMENT_LABEL_ENCODER_PATH = BASE_DIR / "models" / "label_encoder_sentiment.pkl"

# Server configuration
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 5001
