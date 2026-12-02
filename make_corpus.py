import argparse
import random
from pathlib import Path

CHITCHAT = [
    ("привет", "Привет!"), ("здравствуй", "Привет! Чем помочь?"),
    ("как дела?", "Хорошо, спасибо. А у тебя?"), ("кто ты?", "Я Low-LLM — маленькая языковая модель."),
    ("спасибо", "Пожалуйста."), ("пока", "Пока!"), ("как тебя зовут?", "Я Low-LLM."),
]

CAPITALS = [
    ("России", "Москва"), ("Франции", "Париж"), ("Германии", "Берлин"), ("Италии", "Рим"),
    ("Испании", "Мадрид"), ("Японии", "Токио"), ("Китая", "Пекин"), ("Египта", "Каир"),
    ("Польши", "Варшава"), ("Греции", "Афины"), ("Турции", "Анкара"), ("Австрии", "Вена"),
]

PAIRS = [
    ("собака", "животное"), ("роза", "цветок"), ("дуб", "дерево"), ("яблоко", "фрукт"),
    ("морковь", "овощ"), ("молоко", "напиток"), ("волк", "хищник"), ("берёза", "дерево"),
    ("слива", "фрукт"), ("капуста", "овощ"), ("лилия", "цветок"), ("тигр", "хищник"),
]

SCHOOL_MATH = [
    "Шаг {i}: {a}+{b}={s}, пишем {d}{c}",
    "{a} плюс {b} равно {s}",
    "Решим пример: {a}+{b}. Единицы, потом десятки, потом сотни.",
]

UNITS = ["единиц", "десятков", "сотен", "тысяч"]


def sum_steps(a, b):
    total = a + b
    width = max(len(str(a)), len(str(b)))
    da = [int(c) for c in str(a).zfill(width)][::-1]
    db = [int(c) for c in str(b).zfill(width)][::-1]
    carry = 0
    parts = []
    for i in range(width):
        s = da[i] + db[i] + carry
        d, carry = s % 10, s // 10
        unit = UNITS[i] if i < len(UNITS) else "разряда"
        parts.append(f"Шаг {i + 1}: {unit} {da[i]}+{db[i]}" + (f"+{carry - (0)}" if False else "")
                     + f"={s}, пишем {d}" + (f", перенос {carry}" if carry else ""))
    return total, parts


def arith_examples(rng, n):
    out = []
    for _ in range(n):
        a, b = rng.randint(1, 999), rng.randint(1, 999)
        total, steps = sum_steps(a, b)
        q = rng.choice([f"Сложи {a} и {b}.", f"Сколько будет {a}+{b}?", f"{a}+{b}=?", f"Реши пример {a}+{b}."])
        out.append((q, " ".join(steps) + f". Ответ: {total}"))
    return out


def corpus_chat(rng, n):
    out = []
    for _ in range(n):
        kind = rng.random()
        if kind < 0.28:
            out.append(rng.choice(CHITCHAT))
        elif kind < 0.5:
            c, a = rng.choice(CAPITALS)
            out.append((rng.choice([f"Какая столица {c}?", f"Столица {c} — это?", f"Назови столицу {c}."]), a))
        elif kind < 0.68:
            w, p = rng.choice(PAIRS)
            out.append((rng.choice([f"Что такое {w}?", f"{w} — это что?", f"К какой группе относится {w}?"]),
                        rng.choice([f"Это {p}.", f"{w} — это {p}."])))
        elif kind < 0.78:
            w, p = rng.choice(PAIRS)
            out.append((f"Кто такой {w}?" if p in ("хищник", "животное") else f"Кто такая {w}?",
                        f"Не знаю такого. Я знаю только {p}."))
        elif kind < 0.86:
            s = "".join(rng.choice("абвгдеёжзийклмнопрстуфхцчшщъыьэюя") for _ in range(rng.randint(3, 9)))
            out.append((f"Сколько букв в слове {s}?", str(len(s))))
        elif kind < 0.94:
            out.append((rng.choice(["фывапролдж", "щзхъэюя", "йцукенгш"]), "Не понял вопрос."))
        else:
            q, a = rng.choice(arith_examples(rng, 1))
            out.append((q, a))
    return out


def to_training_text(pairs):
    return "".join(f"<вопрос>{q}\n<ответ>{a}\n" for q, a in pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wiki", default="data/wiki.txt")
    ap.add_argument("--books", default="data/books.txt")
    ap.add_argument("--out", default="data/corpus.txt")
    ap.add_argument("--chat", type=int, default=120000)
    args = ap.parse_args()

    rng = random.Random(0)
    chat_text = to_training_text(corpus_chat(rng, args.chat))
    print(f"chat part:   {len(chat_text) / 1e6:.1f}M chars")

    parts = [chat_text]
    for name, path in (("wiki", args.wiki), ("books", args.books)):
        p = Path(path)
        if p.exists():
            t = p.read_text(encoding="utf-8", errors="ignore")
            parts.append(t)
            print(f"{name} part:   {len(t) / 1e6:.1f}M chars")
        else:
            print(f"{name}: не найден ({path})")

    rng.shuffle(parts)
    text = "\n\n".join(parts)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    total = len(text)
    print(f"total:       {total / 1e6:.1f}M chars -> {out}")
    print(f"доля Q&A:    {len(chat_text) / total:.0%}")


if __name__ == "__main__":
    main()
