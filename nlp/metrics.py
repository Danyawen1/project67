"""Macro-F1 и модуль корреляции интенсивности с критичностью."""

from __future__ import annotations

import math
from typing import Any, Callable

from nlp.taxonomy import CRITICALITIES, CRITICALITY_ORDINAL, SENTIMENTS, TARGETS, TOPICS


def macro_f1(y_true: list[str], y_pred: list[str], classes: list[str]) -> float:
    scores: list[float] = []
    for class_name in classes:
        tp = sum(1 for gold, pred in zip(y_true, y_pred) if gold == class_name and pred == class_name)
        fp = sum(1 for gold, pred in zip(y_true, y_pred) if gold != class_name and pred == class_name)
        fn = sum(1 for gold, pred in zip(y_true, y_pred) if gold == class_name and pred != class_name)
        if tp == 0 and fp == 0 and fn == 0:
            scores.append(0.0)
            continue
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        if precision + recall == 0:
            scores.append(0.0)
        else:
            scores.append(2 * precision * recall / (precision + recall))
    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2 or n != len(ys):
        return 0.0
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    if den_x == 0 or den_y == 0:
        return 0.0
    return num / (den_x * den_y)


def correlation_intensity_criticality(
    intensities: list[float],
    criticalities: list[str],
) -> float:
    ordinals = [float(CRITICALITY_ORDINAL[item]) for item in criticalities]
    return abs(pearson(intensities, ordinals))


def score_predictions(
    rows: list[dict[str, Any]],
    predict: Callable[[str], dict[str, Any]],
) -> dict[str, float]:
    gold_topic: list[str] = []
    pred_topic: list[str] = []
    gold_sentiment: list[str] = []
    pred_sentiment: list[str] = []
    gold_criticality: list[str] = []
    pred_criticality: list[str] = []
    intensities: list[float] = []
    for row in rows:
        predicted = predict(row["text"])
        gold_topic.append(row["topic"])
        pred_topic.append(predicted["topic"])
        gold_sentiment.append(row["sentiment"])
        pred_sentiment.append(predicted["sentiment"])
        gold_criticality.append(row["criticality"])
        pred_criticality.append(predicted["criticality"])
        intensities.append(float(predicted["intensity"]))
    return {
        "n": float(len(rows)),
        "topic_macro_f1": macro_f1(gold_topic, pred_topic, list(TOPICS)),
        "sentiment_macro_f1": macro_f1(gold_sentiment, pred_sentiment, list(SENTIMENTS)),
        "criticality_macro_f1": macro_f1(gold_criticality, pred_criticality, list(CRITICALITIES)),
        "abs_correlation": correlation_intensity_criticality(intensities, pred_criticality),
    }


def target_view(metrics: dict[str, float]) -> dict[str, Any]:
    topic_ok = metrics["topic_macro_f1"] >= TARGETS["topic_macro_f1"]
    criticality_ok = metrics["criticality_macro_f1"] >= TARGETS["criticality_macro_f1"]
    correlation_ok = metrics["abs_correlation"] < TARGETS["abs_correlation_max"]
    return {
        "topic_met": topic_ok,
        "criticality_met": criticality_ok,
        "correlation_met": correlation_ok,
    }
