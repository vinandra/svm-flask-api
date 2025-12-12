import json
from pathlib import Path
from typing import Dict, Tuple

import joblib

from config import (
    ADDITIONAL_SYNONYM_PATH,
    LABELS_JSON_PATH,
    QUESTION_LABEL_MAPPING_PATH,
    SENTIMENT_LABEL_ENCODER_PATH,
    TESAURUS_PATH,
)


def _load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class LabelResolver:
    """Helper to map numeric labels to names and to detect sub-labels using synonyms."""

    def __init__(self):
        self.labels = _load_json(LABELS_JSON_PATH)
        self.question_label_mapping = joblib.load(QUESTION_LABEL_MAPPING_PATH)
        self.sentiment_label_encoder = joblib.load(SENTIMENT_LABEL_ENCODER_PATH)
        self.index_to_label = {v: k for k, v in self.question_label_mapping.items()}
        self.synonym_lookup = self._build_synonym_lookup()

    def _build_synonym_lookup(self) -> Dict[str, set]:
        lookup: Dict[str, set] = {}
        sources = [_load_json(TESAURUS_PATH), _load_json(ADDITIONAL_SYNONYM_PATH)]
        for src in sources:
            for key, val in src.items():
                base = key.lower()
                synonyms = {s.lower() for s in val.get("sinonim", [])}
                synonyms.add(base)
                lookup.setdefault(base, set()).update(synonyms)
                for synonym in synonyms:
                    lookup.setdefault(synonym, set()).add(base)
        return lookup

    def label_from_index(self, idx: int) -> str:
        return self.index_to_label.get(int(idx), "Labeling Lanjut")

    def departemen_for_label(self, label_name: str) -> str:
        info = self.labels.get(label_name, {})
        return info.get("departemen", "Labeling Lanjut")

    def _phrase_matches(self, phrase: str, text: str) -> bool:
        phrase = phrase.lower()
        text = text.lower()
        if phrase in text:
            return True
        tokens = phrase.split()
        for token in tokens:
            options = self.synonym_lookup.get(token, {token})
            if not any(opt in text for opt in options):
                return False
        return True

    def detect_sub_labels(self, label_name: str, text: str) -> Tuple[str, str]:
        """Return (sub_label, sub_sub_label) best guess, defaulting to 'Lainnya'."""
        info = self.labels.get(label_name)
        if not info:
            return "Lainnya", "Lainnya"

        text_lower = text.lower()
        sub_label = "Lainnya"
        sub_sub_label = "Lainnya"

        for candidate, sub_items in info.get("sub_labels", {}).items():
            # Direct match or synonym match for the sub label
            options = {candidate.lower()}
            options.update(self.synonym_lookup.get(candidate.lower(), set()))
            if any(opt in text_lower for opt in options):
                sub_label = candidate
                # Try to find a sub-sub label within this sub label
                for child in sub_items:
                    if self._phrase_matches(child, text_lower):
                        sub_sub_label = child
                        break
                break

        return sub_label, sub_sub_label

    def decode_sentiment(self, encoded_label) -> str:
        try:
            return str(self.sentiment_label_encoder.inverse_transform([encoded_label])[0])
        except Exception:
            return "tidak diketahui"
