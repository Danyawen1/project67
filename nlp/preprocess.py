"""Импорт: язык, персональные данные, метки, источник, дубликаты."""

from __future__ import annotations

import re
from typing import Any

from nlp.taxonomy import CRITICALITIES, SENTIMENTS, TOPICS
from nlp.textutil import cyrillic_ratio, fingerprint, normalize

_EMAIL = re.compile(r"[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}", re.IGNORECASE)
_PHONE = re.compile(
    r"(?:(?:\+7|8)[\s\-()]{0,3}\d{3}[\s\-()]{0,3}\d{3}[\s\-]{0,3}\d{2}[\s\-]{0,3}\d{2})"
)
_PASSPORT = re.compile(r"\b\d{4}[\s\-]?\d{6}\b")
_SNILS = re.compile(r"\b\d{3}-\d{3}-\d{3}[\s\-]?\d{2}\b")

# Карта из 13–19 цифр. Короткие суммы вроде «15000» не считаются номером карты.
_CARD_DIGITS = re.compile(r"\d(?:[ \-]?\d){12,18}")


def pii_reasons(text: str) -> list[str]:
    reasons: list[str] = []
    if _EMAIL.search(text):
        reasons.append("электронная почта")
    if _PHONE.search(text):
        reasons.append("телефон")
    if _CARD_DIGITS.search(text):
        reasons.append("номер карты")
    if _PASSPORT.search(text):
        reasons.append("паспорт")
    if _SNILS.search(text):
        reasons.append("СНИЛС")
    return reasons


def redact(text: str) -> str:
    redacted = text
    for pattern in (_EMAIL, _PHONE, _SNILS, _PASSPORT, _CARD_DIGITS):
        redacted = pattern.sub("[персональные данные]", redacted)
    return redacted


def language_reason(text: str) -> str | None:
    folded = normalize(text)
    if len(folded) < 8:
        return "пустой или слишком короткий текст"
    letters = [char for char in text if char.isalpha()]
    if len(letters) < 6:
        return "пустой или слишком короткий текст"
    if cyrillic_ratio(text) < 0.6:
        return "текст не на русском языке"
    return None


def validate_labels(item: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    source = item.get("source")
    if source not in {"open", "synthetic"}:
        reasons.append("источник должен быть open или synthetic")
    topic = item.get("topic")
    if topic is not None and topic not in TOPICS:
        reasons.append("тема вне рубрики")
    sentiment = item.get("sentiment")
    if sentiment is not None and sentiment not in SENTIMENTS:
        reasons.append("тональность вне рубрики")
    criticality = item.get("criticality")
    if criticality is not None and criticality not in CRITICALITIES:
        reasons.append("критичность вне рубрики")
    intensity = item.get("intensity")
    if intensity is not None:
        try:
            value = float(intensity)
        except (TypeError, ValueError):
            reasons.append("интенсивность должна быть числом от 0 до 1")
        else:
            if not 0.0 <= value <= 1.0:
                reasons.append("интенсивность должна быть числом от 0 до 1")
    if source == "synthetic" and not str(item.get("template_id") or "").strip():
        reasons.append("у синтетики нужен идентификатор шаблона")
    if source == "open" and item.get("split") not in {None, "train", "control"}:
        reasons.append("split открытого корпуса: train или control")
    return reasons


def screen_text(text: str) -> list[str]:
    """Причины отбраковки текста. Пустой список — текст можно анализировать."""
    if not isinstance(text, str):
        return ["текст должен быть строкой"]
    reasons: list[str] = []
    lang = language_reason(text)
    if lang:
        reasons.append(lang)
    reasons.extend(pii_reasons(text))
    return reasons


def rejection_record(text: str, reasons: list[str], *, source: str | None = None) -> dict[str, Any]:
    return {
        "fingerprint": fingerprint(text) if isinstance(text, str) else "",
        "reasons": reasons,
        "source": source,
        "redacted_text": redact(text) if isinstance(text, str) else "",
    }
