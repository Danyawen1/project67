"""Фиксированная рубрика: 8 тем, 3 тональности, интенсивность 0–1, 4 уровня критичности."""

from __future__ import annotations

TOPICS: dict[str, str] = {
    "delivery": "Доставка",
    "quality": "Качество товара",
    "refund": "Возврат и обмен",
    "support": "Поддержка",
    "payment": "Оплата заказа",
    "account": "Личный кабинет",
    "staff": "Персонал",
    "availability": "Наличие и сроки",
}

SENTIMENTS: dict[str, str] = {
    "negative": "негативная",
    "neutral": "нейтральная",
    "positive": "позитивная",
}

CRITICALITIES: dict[str, str] = {
    "low": "низкая",
    "medium": "средняя",
    "high": "высокая",
    "escalation": "эскалация",
}

CRITICALITY_ORDINAL: dict[str, int] = {
    "low": 0,
    "medium": 1,
    "high": 2,
    "escalation": 3,
}

# Слова и словосочетания темы. Критичность по ним не считается.
TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "delivery": ("курьер", "посылк", "пункт выдачи", "трек-номер", "доставк", "коробк"),
    "quality": ("царапин", "не включается", "качество товара", "скол"),
    "refund": ("заявка на возврат", "обмен товара", "оформлен возврат"),
    "support": ("служба поддержки", "оператор чата", "тикет", "горячая линия", "сервис"),
    "payment": ("оплата заказа", "промокод", "чек об оплате"),
    "account": ("личный кабинет", "приложение", "авторизац", "код входа"),
    "staff": ("продавец", "кассир", "сотрудник зала", "консультант"),
    "availability": ("нет в наличии", "предзаказ", "срок поставки", "витрин"),
}

# Сила эмоции. На критичность не влияет.
STRONG_NEGATIVE: tuple[str, ...] = (
    "кошмар",
    "ненавиж",
    "бесит",
    "бесиш",
    "отвратитель",
    "ужас",
    "мерзк",
    "возмутитель",
)
STRONG_POSITIVE: tuple[str, ...] = ("обожаю", "восторг", "лучш")
MILD_NEGATIVE: tuple[str, ...] = ("недоволен", "жалоб", "претенз", "неприятн")
MILD_POSITIVE: tuple[str, ...] = (
    "спасибо",
    "отличн",
    "прекрасн",
    "доволен",
    "рекоменду",
    "благодар",
    "вежлив",
)

# Факты и сроки. Эмоциональные слова сюда не входят.
ESCALATION_PHRASES: tuple[str, ...] = (
    "роспотребнадзор",
    "исковое заявление",
    "подам в суд",
    "прокуратур",
    "угроза здоровью",
    "угроза здоров",
    "получил травму",
    "получила травму",
    "получил травм",
)
LONG_STEMS: tuple[str, ...] = ("недел", "месяц", "полгода")
DAMAGE_STEMS: tuple[str, ...] = (
    "руб",
    "сумм",
    "поврежд",
    "ущерб",
    "сломан",
    "дефект",
    "двойное списание",
    "двойного списания",
)
REPEATED_PHRASES: tuple[str, ...] = (
    "повторно",
    "третий раз",
    "в очередной раз",
    "снова обращаюсь",
)

TARGETS = {
    "topic_macro_f1": 0.72,
    "criticality_macro_f1": 0.65,
    "abs_correlation_max": 0.5,
}

OPEN_LICENSE = "CC0-1.0"
OPEN_ORIGIN = (
    "Авторский учебный корпус небанковских обращений: доставка, розница, "
    "маркетплейс, поддержка магазина. Это не выгрузка банка и не реальные "
    "клиентские обращения. Персональных данных нет."
)
OPEN_OBTAINED_AT = "2026-12-15"
OPEN_SOURCE_NAME = "authored-open-2026-12-15"

RULES_MODEL = "rules-rubric-v1"
BASELINE_MODEL = "tfidf-pegasos-svm-v1"
TEMPLATE_MODEL = "template-generator-v1"

INTENSITY_HIGH = 0.7
INTENSITY_LOW_MAX = 0.45


def label_topic(topic_id: str) -> str:
    return TOPICS[topic_id]


def label_sentiment(sentiment_id: str) -> str:
    return SENTIMENTS[sentiment_id]


def label_criticality(criticality_id: str) -> str:
    return CRITICALITIES[criticality_id]


def synthetic_grid() -> list[dict[str, str]]:
    """24 комбинации: каждая тема трижды, все тональности и уровни критичности встречаются."""
    topics = list(TOPICS)
    sentiments = list(SENTIMENTS)
    criticalities = list(CRITICALITIES)
    combos: list[dict[str, str]] = []
    index = 0
    for topic in topics:
        for _ in range(3):
            combos.append(
                {
                    "topic": topic,
                    "sentiment": sentiments[index % len(sentiments)],
                    "criticality": criticalities[index % len(criticalities)],
                }
            )
            index += 1
    if len(combos) != 24:
        raise RuntimeError("сетка синтетики должна содержать 24 комбинации")
    return combos
