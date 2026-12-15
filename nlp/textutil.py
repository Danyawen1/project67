"""Нормализация текста и поиск основ без сторонних морфологий."""

from __future__ import annotations

import hashlib
import re

_YO = str.maketrans({"ё": "е", "Ё": "Е"})
_TOKEN = re.compile(r"[а-яa-z0-9-]{2,}", re.IGNORECASE)


def normalize(text: str) -> str:
    return " ".join(text.translate(_YO).lower().split())


def fingerprint(text: str) -> str:
    folded = normalize(text)
    folded = re.sub(r"[^а-яa-z0-9]+", "", folded)
    return hashlib.sha256(folded.encode("utf-8")).hexdigest()


def contains_term(text: str, term: str) -> bool:
    """Вхождение основы или фразы. Короткие основы не цепляются к середине слова."""
    haystack = normalize(text)
    needle = normalize(term)
    if not needle:
        return False
    if " " in needle or "-" in needle:
        return needle in haystack
    return re.search(rf"(?<![а-яa-z0-9]){re.escape(needle)}", haystack) is not None


def count_term(text: str, term: str, *, block_prefix: str = "") -> int:
    haystack = normalize(text)
    needle = normalize(term)
    if not needle:
        return 0
    if block_prefix:
        pattern = rf"(?<!{re.escape(normalize(block_prefix))})(?<![а-яa-z0-9]){re.escape(needle)}"
    elif " " in needle or "-" in needle:
        return haystack.count(needle)
    else:
        pattern = rf"(?<![а-яa-z0-9]){re.escape(needle)}"
    return len(re.findall(pattern, haystack))


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(normalize(text))


def cyrillic_ratio(text: str) -> float:
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return 0.0
    cyr = sum(1 for char in letters if "а" <= char.lower() <= "я" or char.lower() == "ё")
    return cyr / len(letters)
