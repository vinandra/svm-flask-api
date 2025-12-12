import json
from typing import Dict, Iterable, List

import nltk
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from config import SLANG_LEXICON_PATH


def _ensure_nltk_resource(resource: str, download_name: str) -> bool:
    """Try loading an NLTK resource, download quietly if missing, and fallback if blocked."""
    try:
        nltk.data.find(resource)
        return True
    except LookupError:
        try:
            nltk.download(download_name, quiet=True)
            nltk.data.find(resource)
            return True
        except Exception:
            return False


HAS_PUNKT = _ensure_nltk_resource("tokenizers/punkt", "punkt")
HAS_STOPWORDS = _ensure_nltk_resource("corpora/stopwords", "stopwords")


def load_slang_lexicon(path: str) -> Dict[str, str]:
    with open(path, "r", encoding="utf-8") as f:
        content = f.read().strip()
    lex = json.loads(content)
    return {k.lower(): v.lower() for k, v in lex.items()}


SLANG_LEXICON = load_slang_lexicon(str(SLANG_LEXICON_PATH))

try:
    _STOPWORDS = set(stopwords.words("indonesian")) if HAS_STOPWORDS else set()
except LookupError:
    _STOPWORDS = set()

stemmer = StemmerFactory().create_stemmer()


def tokenize(text: str) -> List[str]:
    if HAS_PUNKT:
        try:
            return word_tokenize(text)
        except LookupError:
            pass
    # fallback sederhana jika resource tidak tersedia
    return text.split()


def normalize_slang(tokens: Iterable[str]) -> List[str]:
    normalized = []
    for token in tokens:
        t_low = token.lower()
        normalized.append(SLANG_LEXICON.get(t_low, t_low))
    return normalized


def remove_stopwords(tokens: Iterable[str]) -> List[str]:
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]


def preprocess_text(text: str) -> str:
    tokens = tokenize(text)
    tokens = normalize_slang(tokens)
    tokens = remove_stopwords(tokens)
    sentence = " ".join(tokens)
    return stemmer.stem(sentence)
