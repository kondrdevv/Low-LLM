import re

DEF_RE = re.compile(r"^([А-ЯЁ][А-Яа-яЁё0-9 \-']{2,40}) — ([А-ЯЁа-яё][^.]{20,240}\.)")


def wiki_qa_pairs(path, max_pairs=None):
    """Достаёт определения из текста Википедии: «X — Y.» -> вопрос про X."""
    seen = set()
    n = 0
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if len(line) < 80:
                continue
            m = DEF_RE.match(line)
            if not m:
                continue
            term = m.group(1).strip()
            definition = m.group(2).strip()
            key = term.lower()
            if key in seen:
                continue
            seen.add(key)
            if len(seen) % 3 == 0:
                q = f"Расскажи, что такое {term}."
            elif len(seen) % 3 == 1:
                q = f"Что такое {term}?"
            else:
                q = f"{term} — это что?"
            yield q, f"{term} — {definition}"
            n += 1
            if max_pairs and n >= max_pairs:
                return
