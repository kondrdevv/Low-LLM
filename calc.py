"""Инструменты для 0.1: калькулятор и даты.

Модель учится не считать/не помнить календарь в весах, а «просить инструмент»:
- <calc>123+456</calc>       → рантайм подставляет <результат>579</результат>
- <date>1 января 2000</date> → <результат>суббота</результат>
- <date>1 января 2000 и 3 января 2000</date> → <результат>2</результат> (дней)

После закрывающего тега рантайм сам вычисляет значение и подаёт результат в
контекст, после чего модель продолжает ответ.

BPE-декодер может вставлять пробелы внутри тегов (`< calc>`, `< результат>`),
поэтому проверки идут через regex с необязательными пробелами.
"""

import ast
import re
from datetime import date

RE_OPEN = re.compile(r"<\s*calc\s*>")
RE_CLOSE = re.compile(r"<\s*/\s*calc\s*>")
RE_DATE_OPEN = re.compile(r"<\s*date\s*>")
RE_DATE_CLOSE = re.compile(r"<\s*/\s*date\s*>")
RE_RES_OPEN = re.compile(r"<\s*результат\s*>")
RE_RES_CLOSE = re.compile(r"<\s*/\s*результат\s*>")

TAG_PREFIXES = (
    "<calc>", "</calc>", "<date>", "</date>", "<результат>", "</результат>",
)

MONTHS = {
    "января": 1, "февраля": 2, "марта": 3, "апреля": 4,
    "мая": 5, "июня": 6, "июля": 7, "августа": 8,
    "сентября": 9, "октября": 10, "ноября": 11, "декабря": 12,
}
WEEKDAYS = ["воскресенье", "понедельник", "вторник", "среда", "четверг", "пятница", "суббота"]
DATE_RE = re.compile(r"(\d{1,2})\s+([а-яё]+)\s+(\d{4})", re.IGNORECASE)


# ------------------------------------------------------------------ калькулятор

def normalize(expr):
    s = expr.strip()
    s = (s.replace("×", "*").replace("·", "*").replace("÷", "/")
         .replace(":", "/").replace("−", "-").replace("–", "-").replace("—", "-"))
    s = re.sub(r"\s+", "", s)
    return s


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _eval(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp):
        a = _eval(node.left)
        b = _eval(node.right)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            if b == 0:
                raise ZeroDivisionError
            return a / b
    raise ValueError("запрещённое выражение")


def evaluate(expr):
    """Вычисляет арифметическое выражение или возвращает None."""
    s = normalize(expr)
    if not s or len(s) > 120:
        return None
    if not re.fullmatch(r"[0-9+\-*/().]+", s):
        return None
    try:
        tree = ast.parse(s, mode="eval")
        value = _eval(tree)
    except Exception:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, float):
        if abs(value - round(value)) < 1e-9:
            return str(int(round(value)))
        return ("%.6f" % value).rstrip("0").rstrip(".")
    return str(value)


# ------------------------------------------------------------------ даты

def parse_dates(text):
    """Все корректные даты вида «1 января 2000» в строке."""
    out = []
    for m in DATE_RE.finditer(text.lower()):
        day = int(m.group(1))
        month = MONTHS.get(m.group(2))
        year = int(m.group(3))
        if month is None:
            continue
        try:
            out.append(date(year, month, day))
        except ValueError:
            continue
    return out


def date_tool(text):
    """Одна дата → день недели; две даты → число дней между ними."""
    dates = parse_dates(text)
    if not dates:
        return None
    if len(dates) == 1:
        return WEEKDAYS[(dates[0].weekday() + 1) % 7]
    return str(abs((dates[1] - dates[0]).days))


# ------------------------------------------------------------------ рендер и инъекция

def render(text):
    """Прячет служебные теги для показа пользователю.

    `<calc>a+b</calc>` → `калькулятор: a+b = N`
    `<date>1 января 2000</date>` → `дата: 1 января 2000 = суббота`

    Функция монотонна по префиксу: дописанный текст не укорачивает результат,
    поэтому её можно использовать при потоковом выводе.
    """
    out = RE_OPEN.sub("калькулятор: ", text)
    out = RE_DATE_OPEN.sub("дата: ", out)
    out = RE_CLOSE.sub("", out)
    out = RE_DATE_CLOSE.sub("", out)
    out = RE_RES_OPEN.sub(" = ", out)
    out = RE_RES_CLOSE.sub("", out)
    out = re.sub(r" = +", " = ", out)
    out = re.sub(r" {2,}", " ", out)
    m = re.search(r"<[^<>]*$", out)
    if m:
        compact = m.group(0).replace(" ", "")
        if any(t.startswith(compact) for t in TAG_PREFIXES):
            out = out[:m.start()]
    return out


class CalcInjector:
    """Отслеживает закрытые вызовы <calc>…</calc> / <date>…</date>."""

    def __init__(self):
        self.done = 0

    def feed(self, text):
        """Возвращает строку `<результат>N</результат>\\n` или None."""
        count = 0
        pos = 0
        while True:
            m_calc = RE_OPEN.search(text, pos)
            m_date = RE_DATE_OPEN.search(text, pos)
            if not m_calc and not m_date:
                return None
            if m_date and (not m_calc or m_date.start() < m_calc.start()):
                kind, m_open, re_close = "date", m_date, RE_DATE_CLOSE
            else:
                kind, m_open, re_close = "calc", m_calc, RE_CLOSE
            m_close = re_close.search(text, m_open.end())
            if not m_close:
                return None
            count += 1
            if count > self.done:
                expr = text[m_open.end():m_close.start()]
                val = evaluate(expr) if kind == "calc" else date_tool(expr)
                if val is None:
                    val = "?"
                self.done = count
                return f"<результат>{val}</результат>\n"
            pos = m_close.end()
