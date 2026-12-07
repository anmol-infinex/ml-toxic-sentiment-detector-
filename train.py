"""Train offline. The web backend only reads the exported model."""
import gzip
import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from benchmark_data import split
from inference import MODEL_PATH, char_features, load_model, word_features


def create_model():
    features = FeatureUnion([
        (name, TfidfVectorizer(analyzer=analyzer, sublinear_tf=True, min_df=2))
        for name, analyzer in [("word", word_features), ("char", char_features)]
    ])
    return Pipeline([("features", features),
                     ("classifier", LogisticRegression(C=4, max_iter=1000, solver="liblinear", random_state=42))])


def train(show_test_output=False):
    project, reviews, holdout, _ = split()
    rows = project + reviews
    model = create_model().fit(
        [r["text"] for r in rows], [r["label"] for r in rows],
        classifier__sample_weight=[1.0] * len(project) + [3.0] * len(reviews))
    if show_test_output:
        print("Held-out review accuracy (ML only):", model.score(
            [r["text"] for r in holdout], [r["label"] for r in holdout]))
    return model


def export(model, path=MODEL_PATH):
    clf = model.named_steps["classifier"]
    weights = clf.coef_[0]
    start = 0
    tables = []
    for _, vectorizer in model.named_steps["features"].transformer_list:
        idfs = vectorizer.idf_
        tables.append({token: [round(idfs[i], 9), round(weights[start + i], 9)]
                       for token, i in vectorizer.vocabulary_.items()})
        start += len(idfs)
    artifact = {"format": 1, "classes": clf.classes_.tolist(),
                "intercept": float(clf.intercept_[0]), "features": tables}
    path.parent.mkdir(exist_ok=True)
    payload = json.dumps(artifact, separators=(",", ":"), sort_keys=True).encode()
    path.write_bytes(gzip.compress(payload, compresslevel=9, mtime=0))


def predict(texts, model_path=None, model=None):
    model = model if model is not None else load_model(model_path)
    return model.predict([texts] if isinstance(texts, str) else texts)


if __name__ == "__main__":
    export(train())
    print("Saved", MODEL_PATH)
