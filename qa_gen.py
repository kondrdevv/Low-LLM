"""Расширенный генератор синтетических Q&A для 0.1.

Совместим с make_corpus_big.py: предоставляет corpus_chat(rng, n) и
инициализацию словаря init_words(path). Генерация чисто rule-based, без LLM.

Ключевые отличия от 0.0.6:
- слова для счёта букв берутся из корпуса (до 150k слов), а не из 45;
- добавлены вычитание, умножение, деление, единицы измерения,
  сравнения чисел, дни недели и арифметика времени;
- дедупликация пар по хешу (до 2,5M уникальных);
- больше шаблонов формулировок.
"""

import random
import re
from datetime import date
from pathlib import Path

import make_corpus as mc

VOWELS = set("аеёиоуыэюя")
DAYS = ["воскресенье", "понедельник", "вторник", "среда", "четверг", "пятница", "суббота"]
MONTHS = [
    "января", "февраля", "марта", "апреля", "мая", "июня",
    "июля", "августа", "сентября", "октября", "ноября", "декабря",
]

_WORDS = list(mc.WORDS)
_SEEN = set()
_MAX_SEEN = 2_500_000
CALC_SHARE = 0.12


def init_words(text_path, limit=80_000):
    """Набирает словарь слов из текста (Википедия), чтобы считать буквы на живых словах."""
    global _WORDS
    if not text_path:
        return len(_WORDS)
    p = Path(text_path)
    if not p.exists():
        return len(_WORDS)
    rx = re.compile(r"[а-яё]{4,12}")
    seen = set(_WORDS)
    with p.open("r", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            for w in rx.findall(line.lower()):
                seen.add(w)
                if len(seen) >= limit:
                    break
            if len(seen) >= limit:
                break
            if i > 600_000:
                break
    if len(seen) > len(_WORDS):
        _WORDS = sorted(seen)
    return len(_WORDS)


def _remember(q, a):
    if len(_SEEN) >= _MAX_SEEN:
        return True
    key = hash((q, a))
    if key in _SEEN:
        return False
    _SEEN.add(key)
    return True


# ------------------------------------------------------------------ домены

def _base(rng):
    return mc.corpus_chat(rng, 1)[0]


def _arith(rng):
    return mc.arith_examples(rng, 1)[0]


def _sub(rng):
    a = rng.randint(10, 999)
    b = rng.randint(1, a - 1)
    q = rng.choice([
        f"Сколько будет {a}-{b}?",
        f"Сколько будет {a} минус {b}?",
        f"Вычти из {a} число {b}.",
        f"{a}-{b}=?",
    ])
    return q, str(a - b)


def _mul(rng):
    a = rng.randint(2, 99)
    b = rng.randint(2, 9)
    q = rng.choice([
        f"Сколько будет {a}×{b}?",
        f"Сколько будет {a} умножить на {b}?",
        f"Умножь {a} на {b}.",
        f"{a}×{b}=?",
    ])
    return q, str(a * b)


def _div(rng):
    b = rng.randint(2, 9)
    c = rng.randint(2, 12)
    a = b * c
    q = rng.choice([
        f"Сколько будет {a}:{b}?",
        f"Сколько будет {a} разделить на {b}?",
        f"Раздели {a} на {b}.",
        f"{a}:{b}=?",
    ])
    return q, str(c)


def _letters(rng):
    w = rng.choice(_WORDS)
    kind = rng.randrange(8)
    if kind == 0:
        q = rng.choice([f"Сколько букв в слове {w}?", f"Сколько букв в слове «{w}»?",
                        f"Из скольких букв состоит слово {w}?"])
        return q, str(len(w))
    if kind == 1:
        n = sum(1 for ch in w if ch in VOWELS)
        q = rng.choice([f"Сколько гласных в слове {w}?", f"Сколько гласных букв в слове «{w}»?"])
        return q, str(n)
    if kind == 2:
        n = sum(1 for ch in w if ch not in VOWELS)
        q = rng.choice([f"Сколько согласных в слове {w}?", f"Сколько согласных букв в слове «{w}»?"])
        return q, str(n)
    if kind == 3:
        return rng.choice([f"Какая первая буква в слове {w}?",
                           f"На какую букву начинается слово {w}?"]), w[0]
    if kind == 4:
        return rng.choice([f"Какая последняя буква в слове {w}?",
                           f"На какую букву заканчивается слово {w}?"]), w[-1]
    if kind == 5:
        return rng.choice([f"Напиши слово {w} заглавными буквами.",
                           f"Переведи слово {w} в верхний регистр."]), w.upper()
    if kind == 6:
        return rng.choice([f"Напиши слово {w} наоборот.",
                           f"Прочитай слово {w} задом наперёд."]), w[::-1]
    ch = rng.choice(sorted(set(w)))
    return rng.choice([f"Сколько букв «{ch}» в слове {w}?",
                       f"Сколько раз буква {ch} встречается в слове {w}?"]), str(w.count(ch))


def _units(rng):
    n = rng.randint(1, 50)
    kind = rng.randrange(6)
    if kind == 0:
        return f"Сколько метров в {n} километрах?", str(n * 1000)
    if kind == 1:
        return f"Сколько сантиметров в {n} метрах?", str(n * 100)
    if kind == 2:
        return f"Сколько граммов в {n} килограммах?", str(n * 1000)
    if kind == 3:
        return f"Сколько секунд в {n} минутах?", str(n * 60)
    if kind == 4:
        return f"Сколько минут в {n} часах?", str(n * 60)
    return f"Сколько копеек в {n} рублях?", str(n * 100)


def _compare(rng):
    a = rng.randint(1, 9999)
    b = rng.randint(1, 9999)
    if a == b:
        b += 1
    q = rng.choice([f"Какое число больше: {a} или {b}?", f"Что больше: {a} или {b}?"])
    return q, str(max(a, b))


def _days_in_month(y, m):
    if m == 2:
        return 29 if (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)) else 28
    return 30 if m in (4, 6, 9, 11) else 31


def _weekday(y, m, d):
    t = [0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4]
    if m < 3:
        y -= 1
    return (y + y // 4 - y // 100 + y // 400 + t[m - 1] + d) % 7


def _weekday_task(rng):
    y = rng.randint(1950, 2070)
    m = rng.randint(1, 12)
    d = rng.randint(1, _days_in_month(y, m))
    phrase = f"{d} {MONTHS[m - 1]} {y}"
    q = rng.choice([
        f"Какой день недели был {phrase} года?",
        f"Какой день недели {phrase}?",
        f"Какой день недели будет {phrase}?",
    ])
    ans = DAYS[_weekday(y, m, d)]
    return q, f"<date>{phrase}</date><результат>{ans}</результат>\nОтвет: {ans}"


def _date_diff_task(rng):
    y1 = rng.randint(1990, 2030)
    m1 = rng.randint(1, 12)
    d1 = rng.randint(1, _days_in_month(y1, m1))
    y2 = rng.randint(1990, 2030)
    m2 = rng.randint(1, 12)
    d2 = rng.randint(1, _days_in_month(y2, m2))
    if (y1, m1, d1) == (y2, m2, d2):
        if d2 < _days_in_month(y2, m2):
            d2 += 1
        else:
            d2 -= 1
    days = abs((date(y2, m2, d2) - date(y1, m1, d1)).days)
    p1 = f"{d1} {MONTHS[m1 - 1]} {y1}"
    p2 = f"{d2} {MONTHS[m2 - 1]} {y2}"
    q = rng.choice([
        f"Сколько дней между {p1} и {p2}?",
        f"Сколько дней от {p1} до {p2}?",
    ])
    return q, f"<date>{p1} и {p2}</date><результат>{days}</результат>\nОтвет: {days}"


def _time_task(rng):
    h = rng.randint(0, 23)
    m = rng.randint(0, 59)
    dh = rng.randint(1, 5)
    dm = rng.randrange(5, 60, 5)
    total = (h * 60 + m + dh * 60 + dm) % (24 * 60)
    ans = f"{total // 60:02d}:{total % 60:02d}"
    q = rng.choice([
        f"Который час будет через {dh} ч {dm} мин после {h:02d}:{m:02d}?",
        f"Который час будет, если к {h:02d}:{m:02d} прибавить {dh} ч {dm} мин?",
        f"Сколько времени будет через {dh} ч {dm} мин после {h:02d}:{m:02d}?",
    ])
    return q, ans


# ------------------------------------------------------------------ калькулятор

def _calc_pair(rng):
    """Арифметика в формате вызова инструмента: <calc>выражение</calc> + <результат>."""
    kind = rng.randrange(7)
    if kind == 0:
        a, b = rng.randint(1, 9999), rng.randint(1, 9999)
        expr, ans = f"{a}+{b}", a + b
        q = rng.choice([f"Сколько будет {a}+{b}?", f"Сколько будет {a} плюс {b}?",
                        f"Посчитай {a} + {b}.", f"Найди сумму {a} и {b}."])
    elif kind == 1:
        a = rng.randint(10, 9999)
        b = rng.randint(1, a - 1)
        expr, ans = f"{a}-{b}", a - b
        q = rng.choice([f"Сколько будет {a}-{b}?", f"Сколько будет {a} минус {b}?",
                        f"Посчитай {a} - {b}.", f"Вычти из {a} число {b}."])
    elif kind == 2:
        a, b = rng.randint(2, 99), rng.randint(2, 99)
        expr, ans = f"{a}*{b}", a * b
        q = rng.choice([f"Сколько будет {a}×{b}?", f"Посчитай {a} * {b}.",
                        f"Умножь {a} на {b}."])
    elif kind == 3:
        b = rng.randint(2, 12)
        c = rng.randint(2, 99)
        a = b * c
        expr, ans = f"{a}/{b}", c
        q = rng.choice([f"Сколько будет {a}:{b}?", f"Раздели {a} на {b}.",
                        f"Посчитай {a} / {b}."])
    elif kind == 4:
        a, b = rng.randint(2, 99), rng.randint(2, 99)
        c = rng.randint(2, 9)
        expr, ans = f"({a}+{b})*{c}", (a + b) * c
        q = rng.choice([f"Сколько будет ({a}+{b})×{c}?", f"Посчитай ({a} + {b}) * {c}."])
    elif kind == 5:
        a, b = rng.randint(2, 99), rng.randint(2, 99)
        if a <= b:
            a, b = max(a, b) + 1, min(a, b)
        c = rng.randint(2, 9)
        expr, ans = f"({a}-{b})*{c}", (a - b) * c
        q = rng.choice([f"Сколько будет ({a}-{b})×{c}?", f"Посчитай ({a} - {b}) * {c}."])
    else:
        a, b = rng.randint(2, 99), rng.randint(2, 99)
        c = rng.randint(2, 9)
        expr, ans = f"{a}*{b}+{c}", a * b + c
        q = rng.choice([f"Сколько будет {a}×{b}+{c}?", f"Посчитай {a} * {b} + {c}."])
    answer = f"<calc>{expr}</calc><результат>{ans}</результат>\nОтвет: {ans}"
    return q, answer


# ------------------------------------------------------------------ сборка

_ARITH_GENS = (_arith, _sub, _mul, _div)

_WEIGHTED = [
    (0.29, _base),
    (0.24, _arith),
    (0.10, _sub),
    (0.08, _mul),
    (0.06, _div),
    (0.12, _letters),
    (0.04, _units),
    (0.03, _compare),
    (0.02, _weekday_task),
    (0.01, _date_diff_task),
    (0.01, _time_task),
]


def next_pair(rng):
    q = a = None
    for _ in range(6):
        r = rng.random()
        acc = 0.0
        gen = _WEIGHTED[-1][1]
        for w, g in _WEIGHTED:
            acc += w
            if r <= acc:
                gen = g
                break
        if gen in _ARITH_GENS and rng.random() < CALC_SHARE:
            q, a = _calc_pair(rng)
        else:
            q, a = gen(rng)
        if _remember(q, a):
            return q, a
    return q, a


def corpus_chat(rng, n):
    return [next_pair(rng) for _ in range(int(n))]


if __name__ == "__main__":
    rng = random.Random(0)
    for _ in range(20):
        q, a = next_pair(rng)
        print(f"Q: {q}\nA: {a}\n")
