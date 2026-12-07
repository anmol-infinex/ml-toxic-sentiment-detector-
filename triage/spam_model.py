"""Small portable inference model for an auxiliary SMS spam signal."""
import gzip
import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

ARTIFACT = Path(__file__).with_name("sms.json.gz")


def tokens(text):
    text = re.sub(r"https?://\S+|www\.\S+", " urltoken ", text.lower())
    text = re.sub(r"\d+", " numbertoken ", text)
    return re.findall("[a-z]+", text)


def features(text):
    words = tokens(text)
    return words + [" ".join(pair) for pair in zip(words, words[1:])]


@lru_cache(maxsize=1)
def load():
    with gzip.open(ARTIFACT, "rt") as f:
        return json.load(f)


def probability(text):
    model = load()
    norm = contribution = 0
    for term, count in Counter(features(text)).items():
        entry = model["weights"].get(term)
        if entry:
            idf, w = entry
            value = (1 + math.log(count)) * idf
            norm += value * value
            contribution += value * w
    logit = model["bias"] + (contribution / math.sqrt(norm) if norm else 0)
    return 1 / (1 + math.exp(-logit))
