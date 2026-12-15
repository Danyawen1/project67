"""Правила рубрики: тема, тональность, интенсивность и критичность независимы.

Критичность считается только по фактам, срокам, повторам и эскалации.
Интенсивность считается только по эмоциональной лексике и восклицаниям.
"""

from __future__ import annotations

from typing import Any

from nlp.taxonomy import (
    CRITICALITIES,
    DAMAGE_STEMS,
    ESCALATION_PHRASES,
    LONG_STEMS,
    MILD_NEGATIVE,
    MILD_POSITIVE,
    REPEATED_PHRASES,
    RULES_MODEL,
    SENTIMENTS,
    STRONG_NEGATIVE,
    STRONG_POSITIVE,
    TOPIC_KEYWORDS,
    TOPICS,
)
from nlp.textutil import count_term, normalize

_EXCLAIM = "!"


def _hits(text: str, terms: tuple[str, ...], *, block_prefix: str = "") -> int:
    return sum(count_term(text, term, block_prefix=block_prefix) for term in terms)


def topic_scores(text: str) -> dict[str, int]:
    return {topic: _hits(text, keywords) for topic, keywords in TOPIC_KEYWORDS.items()}


def predict_topic(text: str) -> str:
    scores = topic_scores(text)
    best = max(scores.values()) if scores else 0
    if best <= 0:
        return "support"
    winners = [topic for topic, score in scores.items() if score == best]
    return winners[0]


def emotion_counts(text: str) -> dict[str, int]:
    return {
        "strong_negative": _hits(text, STRONG_NEGATIVE),
        "strong_positive": _hits(text, STRONG_POSITIVE),
        "mild_negative": _hits(text, MILD_NEGATIVE),
        "mild_positive": _hits(text, MILD_POSITIVE, block_prefix="не"),
        "exclamations": normalize(text).count(_EXCLAIM),
    }


def predict_sentiment(counts: dict[str, int]) -> str:
    negative = 2 * counts["strong_negative"] + counts["mild_negative"]
    positive = 2 * counts["strong_positive"] + counts["mild_positive"]
    if negative > positive and negative > 0:
        return "negative"
    if positive > negative and positive > 0:
        return "positive"
    return "neutral"


def predict_intensity(counts: dict[str, int]) -> float:
    raw = (
        0.08 * counts["exclamations"]
        + 0.22 * counts["strong_negative"]
        + 0.18 * counts["strong_positive"]
        + 0.06 * counts["mild_negative"]
        + 0.05 * counts["mild_positive"]
    )
    return round(min(1.0, raw), 2)


def fact_flags(text: str) -> dict[str, bool]:
    return {
        "escalation": any(count_term(text, phrase) for phrase in ESCALATION_PHRASES),
        "long": any(count_term(text, stem) for stem in LONG_STEMS),
        "damage": any(count_term(text, stem) for stem in DAMAGE_STEMS),
        "repeated": any(count_term(text, phrase) for phrase in REPEATED_PHRASES),
    }


def predict_criticality(flags: dict[str, bool]) -> str:
    if flags["escalation"]:
        return "escalation"
    if flags["damage"] and (flags["long"] or flags["repeated"]):
        return "high"
    if flags["damage"] or flags["long"] or flags["repeated"]:
        return "medium"
    return "low"


def explain_marker(flags: dict[str, bool]) -> str:
    parts: list[str] = []
    if flags["escalation"]:
        parts.append("эскалация: регулятор, суд или вред здоровью")
    if flags["damage"]:
        parts.append("фактический ущерб или сумма")
    if flags["long"]:
        parts.append("длительный срок")
    if flags["repeated"]:
        parts.append("повторные обращения")
    if not parts:
        return (
            "Маркер: фактов ущерба, долгого срока и эскалации нет. "
            "Сила эмоций на критичность не влияет."
        )
    return (
        "Маркер: " + "; ".join(parts) + ". "
        "Критичность считается по фактам и срокам, не по силе эмоций."
    )


def analyze_rules(text: str) -> dict[str, Any]:
    counts = emotion_counts(text)
    flags = fact_flags(text)
    topic = predict_topic(text)
    sentiment = predict_sentiment(counts)
    criticality = predict_criticality(flags)
    return {
        "model": RULES_MODEL,
        "topic": topic,
        "topic_label": TOPICS[topic],
        "sentiment": sentiment,
        "sentiment_label": SENTIMENTS[sentiment],
        "intensity": predict_intensity(counts),
        "criticality": criticality,
        "criticality_label": CRITICALITIES[criticality],
        "marker": explain_marker(flags),
        "flags": flags,
        "emotion": counts,
        "topic_scores": topic_scores(text),
    }
