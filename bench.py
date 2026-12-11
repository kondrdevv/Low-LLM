import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

from bpe import BPE
from model import LowLLM

CAPITALS = [
    ("России", "Москва"), ("Франции", "Париж"), ("Германии", "Берлин"), ("Италии", "Рим"),
    ("Испании", "Мадрид"), ("Японии", "Токио"), ("Китая", "Пекин"), ("Египта", "Каир"),
    ("Польши", "Варшава"), ("Греции", "Афины"), ("Турции", "Анкара"), ("Австрии", "Вена"),
]

CAP_TEMPLATES = [
    "Какая столица {c}?", "Столица {c} — это?", "Назови столицу {c}.",
    "Какой город является столицей {c}?",
]

PAIRS = [
    ("собака", "животное"), ("роза", "цветок"), ("дуб", "дерево"), ("яблоко", "фрукт"),
    ("морковь", "овощ"), ("молоко", "напиток"), ("волк", "хищник"), ("берёза", "дерево"),
    ("слива", "фрукт"), ("капуста", "овощ"), ("лилия", "цветок"), ("тигр", "хищник"),
]

PAIR_TEMPLATES = [
    "Что такое {w}?", "{w} — это что?", "К какой группе относится {w}?",
]

PAIR_ANSWER_STYLES = ["{p}", "Это {p}.", "{w} — это {p}."]


def build_cases():
    r = __import__("random").Random(42)
    cases = []

    for c, a in CAPITALS:
        for t in CAP_TEMPLATES:
            cases.append(("capitals", t.format(c=c), a))

    for w, p in PAIRS:
        for t in PAIR_TEMPLATES:
            cases.append(("categories", t.format(w=w), p))

    words = ["кот", "солнце", "мост", "река", "зима", "город", "книга", "день", "ветер", "поле",
             "азбука", "молоко", "берёза", "зебра", "лампа", "радуга", "чашка", "пирог"]
    for w in words:
        cases.append(("letters", f"Сколько букв в слове {w}?", str(len(w))))

    def steps(a, b):
        total = a + b
        width = max(len(str(a)), len(str(b)))
        da = [int(x) for x in str(a).zfill(width)][::-1]
        db = [int(x) for x in str(b).zfill(width)][::-1]
        carry = 0
        out = []
        units = ["единиц", "десятков", "сотен"]
        for i in range(width):
            s = da[i] + db[i] + carry
            d, carry = s % 10, s // 10
            out.append(f"Шаг {i + 1}: {units[i] if i < len(units) else 'разряда'} {da[i]}+{db[i]}={s}, пишем {d}")
        return total

    r = __import__("random").Random(7)
    for _ in range(40):
        a, b = r.randint(1, 99), r.randint(1, 99)
        cases.append(("arithmetic_2d", f"Сложи {a} и {b}.", str(a + b)))
    for _ in range(30):
        a, b = r.randint(100, 999), r.randint(100, 999)
        cases.append(("arithmetic_3d", f"Сложи {a} и {b}.", str(a + b)))

    garbage = ["фывапролдж", "щзхъэюя", "йцукенгш", "ыапщжриогыщпилмрщшвакпро0зкауфыошпщыарвзпщшфрош",
               "фщшртогипж", "ASDFGHJKL", "1234567890qwerty"]
    for g in garbage:
        cases.append(("refusals", g, None))

    return cases


def contains(answer, expected):
    from re import findall
    nums = findall(r"\d+", answer.replace(" ", ""))
    return expected in nums or expected in answer


@torch.no_grad()
def answer(model, tok, prompt, temp=0.0, n=140, top_k=40, penalty=0.6):
    ids = tok.encode(prompt)
    start = len(ids)
    for _ in range(n):
        logits = model(torch.tensor([ids[-model.seq_len:]]))[0, -1].clone()
        if temp <= 0.01:
            nxt = int(logits.argmax())
        else:
            for t, c in Counter(ids[-64:]).items():
                logits[t] -= penalty * c
            logits = logits / temp
            vals, _ = torch.topk(logits, min(top_k, logits.numel()))
            logits[logits < vals[-1]] = -float("inf")
            nxt = int(torch.multinomial(torch.softmax(logits, dim=-1), 1))
        ids.append(nxt)
        if tok.itos.get(nxt, "") == "\n":
            break
    return tok.decode(ids[start:]).strip()


def score(category, prompt, expected, got):
    if expected is None:
        return "Не понял" in got or "не знаю" in got.lower()
    if category.startswith("arithmetic"):
        tail = got.split("Ответ:")[-1]
        return contains(tail, expected)
    return expected.lower() in got.lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=".")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    tok = BPE.load(f"{args.model}/bpe.json")
    ck = torch.load(f"{args.model}/model.pt", map_location="cpu")
    model = LowLLM.from_checkpoint(ck).eval()

    cases = build_cases()
    by_cat = defaultdict(lambda: [0, 0])
    failures = []

    for i, (cat, q, a) in enumerate(cases, 1):
        prompt = q if "<вопрос>" in q else f"<вопрос>{q}\n<ответ>"
        got = answer(model, tok, prompt, temp=args.temp)
        ok = score(cat, q, a, got)
        by_cat[cat][0] += ok
        by_cat[cat][1] += 1
        if not ok and len(failures) < 25:
            failures.append((cat, q, a, got))
        print(f"\r{i}/{len(cases)}", end="", flush=True)

    print("\n")
    print(f"{'категория':<18}{'верно':>8}{'всего':>8}{'точность':>12}")
    print("-" * 46)
    total_ok = total = 0
    for cat in ("capitals", "categories", "letters", "arithmetic_2d", "arithmetic_3d", "refusals"):
        if cat not in by_cat:
            continue
        ok, n = by_cat[cat]
        total_ok += ok
        total += n
        print(f"{cat:<18}{ok:>8}{n:>8}{ok / n:>11.0%}")
    print("-" * 46)
    print(f"{'ИТОГО':<18}{total_ok:>8}{total:>8}{total_ok / total:>11.0%}")

    if failures:
        print("\nпровалы:")
        for cat, q, a, got in failures[:12]:
            print(f"  [{cat}] {q}\n    ждали: {a}\n    получили: {got[:90]}")

    if args.out:
        Path(args.out).write_text(
            json.dumps(
                {
                    "model": args.model,
                    "step": ck.get("step"),
                    "params": model.count_params(),
                    "temp": args.temp,
                    "results": {c: {"ok": v[0], "total": v[1]} for c, v in by_cat.items()},
                    "failures": failures,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nсохранено: {args.out}")


if __name__ == "__main__":
    main()
