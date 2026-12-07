"""Dependency-free serving of the fitted TF-IDF + binary logistic regression."""
import gzip
import json
import math
from collections import Counter
from pathlib import Path

from preprocess import normalize_for_model

MODEL_PATH = Path(__file__).resolve().parent / "models" / "sentiment.json.gz"


def word_features(text):
    tokens = normalize_for_model(text).split()
    return [" ".join(tokens[i:i + size]) for size in (1, 2)
            for i in range(len(tokens) - size + 1)]


def char_features(text):
    features = []
    for token in normalize_for_model(text).split():
        padded = " " + token + " "
        for size in range(3, min(len(padded), 5) + 1):
            features.extend(padded[i:i + size] for i in range(len(padded) - size + 1))
    return features


class SentimentModel:
    def __init__(self, artifact):
        if artifact["format"] != 1 or artifact["classes"] != ["bad", "good"]:
            raise ValueError("Unsupported model artifact")
        self.classes_ = artifact["classes"]
        self.intercept = artifact["intercept"]
        self.features = artifact["features"]

    def good_probability(self, text):
        logit = self.intercept
        for analyzer, vocabulary in zip((word_features, char_features), self.features):
            norm = contribution = 0.0
            for token, count in Counter(analyzer(text)).items():
                entry = vocabulary.get(token)
                if entry is None:
                    continue
                idf, coefficient = entry
                tfidf = (1 + math.log(count)) * idf
                norm += tfidf * tfidf
                contribution += tfidf * coefficient
            if norm:
                logit += contribution / math.sqrt(norm)
        return 1 / (1 + math.exp(-logit))

    def predict_proba(self, texts):
        scores = [self.good_probability(text) for text in texts]
        return [[1 - good, good] for good in scores]

    def predict(self, texts):
        return ["good" if self.good_probability(text) > 0.5 else "bad" for text in texts]


def load_model(model_path=None):
    with gzip.open(model_path or MODEL_PATH, "rt", encoding="utf-8") as stream:
        return SentimentModel(json.load(stream))
