"""Fixed cross-domain split. Exclude duplicates across sources and conflicting labels."""
import csv
from collections import defaultdict
from pathlib import Path

from preprocess import normalize_text

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def unique(rows_to_check, blocked=()):
    labels = defaultdict(set)
    examples = {}
    for row in rows_to_check:
        key = normalize_text(row["text"])
        labels[key].add(row["label"])
        examples.setdefault(key, row)
    return [row for key, row in examples.items()
            if key and key not in blocked and len(labels[key]) == 1
            and row["label"] in {"good", "bad"}]


def split():
    project = unique(rows("train.csv"))
    prior = {normalize_text(r["text"]) for r in project}
    reviews = unique(rows("data/reviews.csv"), prior)
    # If identical reviews occur in multiple domains, unique() retains one copy.
    train = [r for r in reviews if r["domain"] != "yelp"]
    holdout = [r for r in reviews if r["domain"] == "yelp"]
    seen = prior | {normalize_text(r["text"]) for r in train}
    regression = unique(rows("test.csv"), seen)
    return project, train, holdout, regression
