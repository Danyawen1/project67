"""Базовая линия: TF-IDF и линейный SVM (Pegasos, one-vs-rest).

Интенсивность SVM не предсказывает: шкала 0–1 берётся из словаря эмоций,
потому что критичность и сила эмоции в рубрике независимы.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from typing import Any

from nlp.analyze import analyze_rules, explain_marker, fact_flags
from nlp.taxonomy import BASELINE_MODEL, CRITICALITIES, SENTIMENTS, TOPICS
from nlp.textutil import tokens

_LAMBDA = 0.02
_EPOCHS = 18
_SEED = 67


def _docs_tokens(texts: list[str]) -> list[list[str]]:
    rows: list[list[str]] = []
    for text in texts:
        words = tokens(text)
        bigrams = [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
        rows.append(words + bigrams)
    return rows


def _vectorize(docs: list[list[str]]) -> tuple[list[dict[str, float]], dict[str, float]]:
    df: Counter[str] = Counter()
    tfs: list[Counter[str]] = []
    for doc in docs:
        counts = Counter(doc)
        tfs.append(counts)
        df.update(counts.keys())
    n_docs = max(1, len(docs))
    idf = {term: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0 for term, freq in df.items()}
    vectors: list[dict[str, float]] = []
    for counts in tfs:
        raw = {term: (1.0 + math.log(freq)) * idf[term] for term, freq in counts.items() if term in idf}
        norm = math.sqrt(sum(value * value for value in raw.values())) or 1.0
        vectors.append({term: value / norm for term, value in raw.items()})
    return vectors, idf


def _project(counts: Counter[str], idf: dict[str, float]) -> dict[str, float]:
    raw = {
        term: (1.0 + math.log(freq)) * idf[term]
        for term, freq in counts.items()
        if term in idf and freq > 0
    }
    norm = math.sqrt(sum(value * value for value in raw.values())) or 1.0
    return {term: value / norm for term, value in raw.items()}


def _dot(weights: dict[str, float], features: dict[str, float]) -> float:
    if len(weights) < len(features):
        return sum(value * features.get(key, 0.0) for key, value in weights.items())
    return sum(value * weights.get(key, 0.0) for key, value in features.items())


class _BinarySVM:
    def __init__(self) -> None:
        self.weights: dict[str, float] = {}
        self.bias = 0.0

    def fit(self, vectors: list[dict[str, float]], labels: list[int]) -> None:
        weights: dict[str, float] = {}
        bias = 0.0
        step = 1
        order = list(range(len(vectors)))
        rng = random.Random(_SEED)
        for _ in range(_EPOCHS):
            rng.shuffle(order)
            for index in order:
                features = vectors[index]
                target = labels[index]
                score = bias + _dot(weights, features)
                rate = 1.0 / (_LAMBDA * step)
                decay = max(0.0, 1.0 - rate * _LAMBDA)
                if decay != 1.0:
                    for key in list(weights):
                        weights[key] *= decay
                    bias *= decay
                if target * score < 1.0:
                    for key, value in features.items():
                        weights[key] = weights.get(key, 0.0) + rate * target * value
                    bias += rate * target
                step += 1
        self.weights = {key: value for key, value in weights.items() if abs(value) > 1e-8}
        self.bias = bias

    def score(self, features: dict[str, float]) -> float:
        return self.bias + _dot(self.weights, features)


class BaselineModel:
    def __init__(self) -> None:
        self.idf: dict[str, float] = {}
        self.models: dict[str, dict[str, _BinarySVM]] = {}
        self.ready = False

    def fit(self, texts: list[str], rows: list[dict[str, Any]]) -> None:
        docs = _docs_tokens(texts)
        vectors, idf = _vectorize(docs)
        self.idf = idf
        self.models = {
            "topic": self._fit_task(vectors, [row["topic"] for row in rows], list(TOPICS)),
            "sentiment": self._fit_task(vectors, [row["sentiment"] for row in rows], list(SENTIMENTS)),
            "criticality": self._fit_task(
                vectors, [row["criticality"] for row in rows], list(CRITICALITIES)
            ),
        }
        self.ready = True

    def _fit_task(
        self,
        vectors: list[dict[str, float]],
        labels: list[str],
        classes: list[str],
    ) -> dict[str, _BinarySVM]:
        fitted: dict[str, _BinarySVM] = {}
        for class_name in classes:
            model = _BinarySVM()
            binary = [1 if label == class_name else -1 for label in labels]
            if any(bit == 1 for bit in binary) and any(bit == -1 for bit in binary):
                model.fit(vectors, binary)
            fitted[class_name] = model
        return fitted

    def _featurize(self, text: str) -> dict[str, float]:
        words = tokens(text)
        bigrams = [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
        return _project(Counter(words + bigrams), self.idf)

    def _predict_task(self, features: dict[str, float], task: str, classes: list[str]) -> str:
        best_label = classes[0]
        best_score = -1e100
        for class_name in classes:
            score = self.models[task][class_name].score(features)
            if score > best_score:
                best_label = class_name
                best_score = score
        return best_label

    def predict(self, text: str) -> dict[str, Any]:
        if not self.ready:
            raise RuntimeError("базовая линия не обучена")
        rules = analyze_rules(text)
        features = self._featurize(text)
        topic = self._predict_task(features, "topic", list(TOPICS))
        sentiment = self._predict_task(features, "sentiment", list(SENTIMENTS))
        criticality = self._predict_task(features, "criticality", list(CRITICALITIES))
        flags = fact_flags(text)
        return {
            "model": BASELINE_MODEL,
            "topic": topic,
            "topic_label": TOPICS[topic],
            "sentiment": sentiment,
            "sentiment_label": SENTIMENTS[sentiment],
            "intensity": rules["intensity"],
            "criticality": criticality,
            "criticality_label": CRITICALITIES[criticality],
            "marker": explain_marker(flags),
            "flags": flags,
            "fact_criticality": rules["criticality"],
        }


def train_baseline(rows: list[dict[str, Any]]) -> BaselineModel:
    model = BaselineModel()
    usable = [
        row
        for row in rows
        if row.get("topic") in TOPICS
        and row.get("sentiment") in SENTIMENTS
        and row.get("criticality") in CRITICALITIES
        and isinstance(row.get("text"), str)
    ]
    if len(usable) < 8:
        return model
    model.fit([row["text"] for row in usable], usable)
    return model
