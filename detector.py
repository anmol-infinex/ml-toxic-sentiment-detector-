from difflib import get_close_matches
from functools import lru_cache

from preprocess import CONTRAST_WORDS, normalize_text, normalize_tokens
from vocabulary import (
    BAD_PHRASES, BAD_WORDS, GOOD_PHRASES, GOOD_WORDS,
    INDIRECT_BAD_PHRASES, SEVERE_BAD_PHRASES,
)


BAD_WORD_SET = set(BAD_WORDS)
GOOD_WORD_SET = set(GOOD_WORDS)
NEGATIONS = {"not", "no", "never"}


PHRASES = [(normalize_text(phrase).split(), kind) for phrases, kind in (
    (GOOD_PHRASES, "good_terms"), (BAD_PHRASES, "bad_terms"),
    (INDIRECT_BAD_PHRASES, "indirect_bad_terms")) for phrase in sorted(phrases, key=len, reverse=True)]
SEVERE = set(SEVERE_BAD_PHRASES)


@lru_cache(maxsize=2048)
def _similar_bad_word(token):
    return get_close_matches(token, BAD_WORDS, n=1, cutoff=0.90) if 5 <= len(token) <= 18 else []


def _add_unique(items, value):
    if value not in items:
        items.append(value)


def _previous_window(tokens, index, size=3):
    window = tokens[max(0, index - size):index]
    last_contrast = _last_contrast_index(window)
    return window[last_contrast + 1:]


def _last_contrast_index(tokens):
    indexes = [index for index, token in enumerate(tokens) if token in CONTRAST_WORDS]
    return indexes[-1] if indexes else -1


def analyze_rules(sentence):
    """Extract rule signals. These support ML instead of replacing it."""
    tokens = normalize_tokens(sentence)
    signals = {
        "bad_terms": [],
        "severe_terms": [],
        "good_terms": [],
        "negated_bad_terms": [],
        "negated_good_terms": [],
        "after_contrast_bad_terms": [],
        "after_contrast_good_terms": [],
        "indirect_bad_terms": [],
        "unknown_tokens": [],
    }
    contrast_index = _last_contrast_index(tokens)

    for parts, kind in PHRASES:
        size = len(parts)
        for start in range(len(tokens) - size + 1):
            if tokens[start:start + size] != parts:
                continue
            if any(t in NEGATIONS for t in _previous_window(tokens, start)):
                continue
            phrase = " ".join(parts)
            target = "severe_terms" if phrase in SEVERE else kind
            _add_unique(signals[target], phrase)
            break

    for index, token in enumerate(tokens):
        previous = _previous_window(tokens, index)
        is_negated = any(word in NEGATIONS for word in previous)
        after_contrast = contrast_index >= 0 and index > contrast_index

        if token in BAD_WORD_SET:
            if is_negated:
                _add_unique(signals["negated_bad_terms"], f"not {token}")
            else:
                _add_unique(signals["bad_terms"], token)
                if after_contrast:
                    _add_unique(signals["after_contrast_bad_terms"], token)
            continue

        if token in GOOD_WORD_SET:
            if is_negated:
                _add_unique(signals["negated_good_terms"], f"not {token}")
            else:
                _add_unique(signals["good_terms"], token)
                if after_contrast:
                    _add_unique(signals["after_contrast_good_terms"], token)
            continue

        if len(token) >= 5 and not is_negated:
            match = _similar_bad_word(token)
            if match:
                _add_unique(signals["bad_terms"], match[0])
            else:
                signals["unknown_tokens"].append(token)
        else:
            # Short tokens not in any vocabulary are also unknown
            signals["unknown_tokens"].append(token)

    return signals


def _model_probabilities(sentence, model):
    probabilities = model.predict_proba([sentence])[0]
    return dict(zip(model.classes_, probabilities))


def classify_sentence(sentence, model=None):
    sentence = str(sentence or "").strip()
    if not sentence:
        return {
            "label": "bad",
            "confidence": 0.0,
            "bad_terms": [],
            "source": "empty_input",
            "explanation": "Please enter a sentence.",
        }

    signals = analyze_rules(sentence)
    if model is None:
        ml_probs = {"bad": 0.5, "good": 0.5}
    else:
        ml_probs = _model_probabilities(sentence, model)

    bad_score = float(ml_probs.get("bad", 0.0))
    good_score = float(ml_probs.get("good", 0.0))

    # Rules adjust confidence. They do not blindly replace the ML prediction.
    bad_score += min(0.70, 0.35 * len(signals["severe_terms"]))
    bad_score += min(0.35, 0.12 * len(signals["bad_terms"]))
    bad_score += min(0.50, 0.25 * len(signals["after_contrast_bad_terms"]))
    bad_score += 1.05 * bool(signals["negated_good_terms"])
    # Indirect negativity / sarcasm boost (capped to avoid over-riding ML)
    bad_score += min(0.7, 0.35 * len(signals["indirect_bad_terms"]))
    good_score += min(0.45, 0.35 * len(signals["good_terms"]))
    good_score += min(0.40, 0.20 * len(signals["after_contrast_good_terms"]))
    good_score += 1.05 * bool(signals["negated_bad_terms"])

    # Contrast amplification: if post-contrast bad terms dominate, penalize good.
    # In "A but B", B carries the dominant sentiment — amplify that signal.
    after_bad = len(signals["after_contrast_bad_terms"])
    after_good = len(signals["after_contrast_good_terms"])
    if after_bad > after_good:
        bad_score *= 1.6
        good_score *= 0.8
    elif after_good > after_bad:
        good_score *= 1.6
        bad_score *= 0.8
    total = bad_score + good_score
    bad_confidence = bad_score / total if total else 0.5
    good_confidence = good_score / total if total else 0.5

    if bad_confidence >= good_confidence:
        label = "bad"
        confidence = bad_confidence
    else:
        label = "good"
        confidence = good_confidence

    bad_terms = signals["severe_terms"] + signals["bad_terms"] + signals["negated_good_terms"]
    if signals["indirect_bad_terms"]:
        bad_terms.extend(signals["indirect_bad_terms"])
    if label == "good" and signals["negated_bad_terms"]:
        bad_terms = []

    return {
        "label": label,
        "confidence": round(confidence, 4),
        "bad_terms": bad_terms,
        "source": "ml_plus_rules",
        "model_probability": {key: round(float(value), 4) for key, value in ml_probs.items()},
        "rule_signals": signals,
    }


def find_bad_terms(sentence):
    result = classify_sentence(sentence)
    return result["bad_terms"]
