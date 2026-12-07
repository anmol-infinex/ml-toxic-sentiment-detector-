"""Evaluate the deployed pipeline, including rule adjustments."""
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from benchmark_data import split
from detector import classify_sentence
from inference import load_model


def evaluate(model, rows):
    truth = [row["label"] for row in rows]
    predictions = [classify_sentence(row["text"], model)["label"] for row in rows]
    return {"n": len(rows), "accuracy": round(accuracy_score(truth, predictions), 4),
            "macro_f1": round(f1_score(truth, predictions, average="macro"), 4),
            "matrix_bad_good": confusion_matrix(truth, predictions, labels=["bad", "good"]).tolist()}


if __name__ == "__main__":
    project, reviews, holdout, regression = split()
    print(f"Training: {len(project)} project sentences and {len(reviews)} reviews")
    model = load_model()
    for name, records in [("Yelp", holdout), ("Repository", regression)]:
        print(name, evaluate(model, records))
