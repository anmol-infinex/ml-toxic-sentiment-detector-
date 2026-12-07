"""Run from the project root: python -m triage.train_sms path/to/uci.zip"""
import gzip
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from .spam_model import ARTIFACT, features, probability, tokens


def main(archive):
    groups = {}
    with ZipFile(archive) as z:
        for line in z.read("SMSSpamCollection").decode().splitlines():
            label, text = line.split("\t", 1)
            key = " ".join(tokens(text))
            if key:
                groups.setdefault(key, set()).add(label)
    pairs = sorted((text, labels.pop()) for text, labels in groups.items() if len(labels) == 1)
    x, y = zip(*pairs)
    train, test, labels, truth = train_test_split(x, y, stratify=y, test_size=.2, random_state=42)
    vec = TfidfVectorizer(analyzer=features, min_df=2, sublinear_tf=True)
    clf = LogisticRegression(C=5, class_weight="balanced", solver="liblinear", random_state=42)
    clf.fit(vec.fit_transform(train), labels)
    idf = vec.idf_
    artifact = {"bias": float(clf.intercept_[0]), "weights": {term: [round(idf[i], 8), round(clf.coef_[0,i], 8)]
                for term, i in vec.vocabulary_.items()}}
    payload = json.dumps(artifact, sort_keys=True, separators=(",", ":")).encode()
    ARTIFACT.write_bytes(gzip.compress(payload, mtime=0))
    probability_values = clf.predict_proba(vec.transform(test))[:, 1]
    assert max(abs(p - probability(t)) for p, t in zip(probability_values, test)) < 1e-7
    predicted = ["spam" if p >= .5 else "ham" for p in probability_values]
    precision, recall, f1, _ = precision_recall_fscore_support(truth, predicted, average="binary", pos_label="spam")
    print("archive SHA256", hashlib.sha256(Path(archive).read_bytes()).hexdigest())
    print("train", len(train), "test", len(test), "precision", precision, "recall", recall, "F1", f1)
    print("true rows / predicted columns = ham, spam", confusion_matrix(truth, predicted, labels=["ham", "spam"]).tolist())


if __name__ == "__main__":
    main(sys.argv[1])
