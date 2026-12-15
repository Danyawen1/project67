"""Собирает открытый учебный корпус и проверяет, что правила восстанавливают метки.

Запуск из корня репозитория: python scripts/build_corpus.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nlp.analyze import analyze_rules
from nlp.examples import CALM_DAMAGE, EMOTION_NO_FACTS
from nlp.taxonomy import OPEN_LICENSE, OPEN_OBTAINED_AT, OPEN_ORIGIN, OPEN_SOURCE_NAME, TOPICS
from nlp.textutil import fingerprint

OUT = ROOT / "data" / "seed"

OPENERS: dict[str, dict[str, tuple[str, ...]]] = {
    "delivery": {
        "train": (
            "Курьер вёз посылку, трек-номер в пункте выдачи обновлялся.",
            "Доставка завершилась тем, что курьер оставил посылку у пункта выдачи.",
        ),
        "control": (
            "Посылка стоит на доставке, курьер не отметил трек-номер.",
            "В пункте выдачи нет посылки, хотя курьер закрыл доставку.",
        ),
    },
    "quality": {
        "train": (
            "На крышке царапина и скол, качество товара такое, что устройство не включается.",
            "Качество товара просело: скол, царапина, и прибор не включается.",
        ),
        "control": (
            "Царапина и скол видны сразу, качество товара плохое, устройство не включается.",
            "Устройство не включается, на панели царапина и скол, страдает качество товара.",
        ),
    },
    "refund": {
        "train": (
            "Подана заявка на возврат, также запрошен обмен товара, оформлен возврат по регламенту.",
            "Обмен товара запущен вместе с заявкой на возврат, оформлен возврат документально.",
        ),
        "control": (
            "Заявка на возврат принята, обмен товара начат, оформлен возврат без спора.",
            "Оформлен возврат, заявка на возврат и обмен товара ждут сверки.",
        ),
    },
    "support": {
        "train": (
            "Служба поддержки открыла тикет, оператор чата ответил, горячая линия молчала.",
            "Оператор чата создал тикет, служба поддержки и горячая линия подтвердили номер.",
        ),
        "control": (
            "Тикет висит, оператор чата молчит, служба поддержки перевела на горячую линию.",
            "Горячая линия и служба поддержки не связали тикет, оператор чата вышел.",
        ),
    },
    "payment": {
        "train": (
            "Оплата заказа прошла, промокод не применился, чек об оплате сохранён.",
            "Промокод отклонён при оплате заказа, чек об оплате уже выписан.",
        ),
        "control": (
            "Чек об оплате не открывается, оплата заказа зависла, промокод погашен.",
            "Оплата заказа и промокод разошлись, чек об оплате показывает другое.",
        ),
    },
    "account": {
        "train": (
            "Личный кабинет и приложение не проходят авторизацию, код входа не приходит.",
            "Авторизация в приложении сорвалась, личный кабинет скрыл код входа.",
        ),
        "control": (
            "Приложение сбрасывает авторизацию, код входа в личный кабинет пустой.",
            "Код входа не доходит, личный кабинет и приложение просят авторизацию снова.",
        ),
    },
    "staff": {
        "train": (
            "Продавец и кассир спорили, сотрудник зала звал консультанта.",
            "Консультант не вышел к кассе, продавец, кассир и сотрудник зала были рядом.",
        ),
        "control": (
            "Кассир молчал, продавец ушёл, сотрудник зала не позвал консультанта.",
            "Сотрудник зала и консультант говорили тихо, продавец и кассир не подошли.",
        ),
    },
    "availability": {
        "train": (
            "На витрине пусто, товара нет в наличии, предзаказ сдвинул срок поставки.",
            "Предзаказ без даты, на витрине пусто, позиции нет в наличии, срок поставки пуст.",
        ),
        "control": (
            "Срок поставки неизвестен, предзаказ висит, на витрине пусто и товара нет в наличии.",
            "Товара нет в наличии, витрина пустая, предзаказ не назвал срок поставки.",
        ),
    },
}

FACTS: dict[str, tuple[str, ...]] = {
    "low": (
        "Конкретных потерь и долгого календарного ожидания здесь нет.",
        "В этом описании нет поломки и нет многонедельного ожидания.",
    ),
    "medium_damage": (
        "Есть дефект, ущерб составил 2400 рублей, всё выяснилось за одни сутки.",
        "Дефект оценили в 2400 рублей, вопрос закрыли за одни сутки.",
    ),
    "medium_time": (
        "Ситуация тянется уже пять недель, поломку и стоимость не указываю.",
        "Жду уже пять недель и не называю поломку или стоимость.",
    ),
    "high": (
        "Сумма ущерба 15000 рублей, товар повреждён, жду уже семь недель.",
        "Ущерб 15000 рублей, покупка повреждена, срок уже семь недель.",
    ),
    "escalation": (
        "Готовлю исковое заявление и обращусь в Роспотребнадзор.",
        "Есть угроза здоровью: получила травму и подам в суд.",
    ),
}

TONES: dict[str, tuple[str, ...]] = {
    "neg_strong": (
        "Это кошмар, я ненавижу происходящее, всё отвратительно и меня бесит!!!",
        "Кошмар и ещё раз кошмар, ненавижу это, отвратительно, бесит!!!",
    ),
    "neg_mild": (
        "Я недоволен и оставляю спокойную жалобу.",
        "Оставляю жалобу: я недоволен, тон претензии сдержанный.",
    ),
    "neutral": (
        "Сообщаю сведения для проверки статуса без оценки.",
        "Передаю описание ситуации для сверки статуса.",
    ),
    "pos": (
        "Спасибо, я доволен, всё отличное и вежливое.",
        "Благодарю, отличный итог, я доволен и рекомендую.",
    ),
    "pos_strong": (
        "Восторг, обожаю такой результат, это лучший опыт!!!",
        "Обожаю, сплошной восторг, лучший исход!!!",
    ),
}

SENTIMENT_OF = {
    "neg_strong": "negative",
    "neg_mild": "negative",
    "neutral": "neutral",
    "pos": "positive",
    "pos_strong": "positive",
}

TRAIN_PATTERN = [
    ("neg_strong", "low"),
    ("neg_mild", "low"),
    ("neutral", "low"),
    ("pos", "medium"),
    ("neg_strong", "medium"),
    ("neutral", "medium"),
    ("neg_mild", "high"),
    ("pos_strong", "high"),
    ("neutral", "high"),
    ("neg_strong", "escalation"),
    ("pos", "escalation"),
    ("neutral", "escalation"),
]

CONTROL_PATTERN = [
    ("neg_strong", "low"),
    ("neg_mild", "high"),
    ("neutral", "escalation"),
    ("pos", "low"),
    ("pos_strong", "medium"),
    ("neg_strong", "high"),
    ("neg_mild", "low"),
    ("neutral", "medium"),
    ("pos", "escalation"),
    ("neg_strong", "escalation"),
    ("pos_strong", "low"),
    ("neutral", "high"),
    ("neg_mild", "medium"),
]


def _fact(criticality: str, index: int, split: str) -> str:
    variant = 0 if split == "train" else 1
    if criticality == "low":
        return FACTS["low"][variant]
    if criticality == "medium":
        key = "medium_damage" if index % 2 == 0 else "medium_time"
        return FACTS[key][variant]
    if criticality == "high":
        return FACTS["high"][variant]
    return FACTS["escalation"][index % 2]


def _record(topic: str, split: str, index: int, kind: str, criticality: str) -> dict[str, object]:
    variant = 0 if split == "train" else 1
    opener = OPENERS[topic][split][index % 2]
    text = f"{opener} {_fact(criticality, index, split)} {TONES[kind][variant]}"
    predicted = analyze_rules(text)
    sentiment = SENTIMENT_OF[kind]
    if predicted["topic"] != topic:
        raise SystemExit(f"{split} {topic} #{index}: тема {predicted['topic']} != {topic}\n{text}")
    if predicted["sentiment"] != sentiment:
        raise SystemExit(
            f"{split} {topic} #{index}: тональность {predicted['sentiment']} != {sentiment}\n{text}"
        )
    if predicted["criticality"] != criticality:
        raise SystemExit(
            f"{split} {topic} #{index}: критичность {predicted['criticality']} != {criticality}\n{text}"
        )
    if kind in {"neg_strong", "pos_strong"} and predicted["intensity"] < 0.7:
        raise SystemExit(f"низкая интенсивность у сильной эмоции: {text} -> {predicted['intensity']}")
    if kind not in {"neg_strong", "pos_strong"} and predicted["intensity"] > 0.45:
        raise SystemExit(f"высокая интенсивность у спокойного текста: {text} -> {predicted['intensity']}")
    return {
        "id": f"open-{split}-{topic}-{index:02d}",
        "text": text,
        "source": "open",
        "split": split,
        "license": OPEN_LICENSE,
        "origin": OPEN_ORIGIN,
        "source_name": OPEN_SOURCE_NAME,
        "obtained_at": OPEN_OBTAINED_AT,
        "topic": topic,
        "sentiment": sentiment,
        "intensity": predicted["intensity"],
        "criticality": criticality,
        "template_id": None,
    }


def _canon() -> list[dict[str, object]]:
    specs = [
        (
            "open-control-canon-calm",
            CALM_DAMAGE,
            "delivery",
            "neutral",
            "high",
            False,
        ),
        (
            "open-control-canon-emotion",
            EMOTION_NO_FACTS,
            "support",
            "negative",
            "low",
            True,
        ),
    ]
    rows = []
    for item_id, text, topic, sentiment, criticality, strong in specs:
        predicted = analyze_rules(text)
        if predicted["topic"] != topic or predicted["sentiment"] != sentiment or predicted["criticality"] != criticality:
            raise SystemExit(f"канонический пример {item_id} разошёлся с рубрикой: {predicted}")
        if strong and predicted["intensity"] < 0.7:
            raise SystemExit(f"каноническая интенсивность низкая: {predicted['intensity']}")
        if not strong and predicted["intensity"] > 0.45:
            raise SystemExit(f"каноническая интенсивность высокая: {predicted['intensity']}")
        rows.append(
            {
                "id": item_id,
                "text": text,
                "source": "open",
                "split": "control",
                "license": OPEN_LICENSE,
                "origin": OPEN_ORIGIN,
                "source_name": OPEN_SOURCE_NAME,
                "obtained_at": OPEN_OBTAINED_AT,
                "topic": topic,
                "sentiment": sentiment,
                "intensity": predicted["intensity"],
                "criticality": criticality,
                "template_id": None,
            }
        )
    return rows


def main() -> None:
    train = []
    control = []
    for topic in TOPICS:
        for index, (kind, criticality) in enumerate(TRAIN_PATTERN):
            train.append(_record(topic, "train", index, kind, criticality))
        for index, (kind, criticality) in enumerate(CONTROL_PATTERN):
            control.append(_record(topic, "control", index, kind, criticality))
    control.extend(_canon())
    fingerprints = [fingerprint(str(row["text"])) for row in train + control]
    if len(fingerprints) != len(set(fingerprints)):
        raise SystemExit("в открытом корпусе есть дубликаты")
    train_fp = {fingerprint(str(row["text"])) for row in train}
    control_fp = {fingerprint(str(row["text"])) for row in control}
    if train_fp & control_fp:
        raise SystemExit("обучение и контроль пересекаются")
    if len(control) < 100:
        raise SystemExit(f"контроль меньше 100: {len(control)}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "open_train.json").write_text(json.dumps(train, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "open_control.json").write_text(
        json.dumps(control, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"train {len(train)} control {len(control)}")


if __name__ == "__main__":
    main()
