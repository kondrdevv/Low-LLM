"""Сборка большого корпуса из нескольких файлов.

Читает потоком, режет на абзацы, выкидывает дубли, подмешивает Q&A.
Корпус пишется в один файл — дальше его читает pretrain.py кусками.

    python make_corpus_big.py --inputs data/wiki.txt data/books.txt \
        --out data --qa-share 0.15 --max-gb 3
"""

import argparse
import random
import zlib
from pathlib import Path

from make_corpus import to_training_text
import qa_gen
from qa_wiki import wiki_qa_pairs

CHARS_PER_TOKEN = 2.36


ARCHAIC = set("ѣіѳѵ")
# буквы, характерные для украинского/белорусского/сербского, — языковые примеси FineWeb-2 RU
NON_RUS = set("їєґўђћџ")


def keep_paragraph(p, min_len, max_len):
    if not (min_len <= len(p) <= max_len):
        return False
    low = p.lower()
    if any(ch in ARCHAIC or ch in NON_RUS for ch in low):
        return False
    if "http://" in p or "https://" in p:
        return False
    digits = sum(ch.isdigit() for ch in p)
    if digits > len(p) * 0.12:
        return False
    letters = cyr = 0
    for ch in low:
        if ch.isalpha():
            letters += 1
            if "а" <= ch <= "я" or ch == "ё":
                cyr += 1
    if not letters or cyr < letters * 0.8:
        return False
    return True


def iter_paragraphs(path, min_len=200, max_len=4000):
    buf, size = [], 0
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                if buf:
                    p = " ".join(buf)
                    if keep_paragraph(p, min_len, max_len):
                        yield p
                    buf, size = [], 0
                continue
            buf.append(s)
            size += len(s)
            if size > max_len:
                p = " ".join(buf)
                if keep_paragraph(p, min_len, max_len):
                    yield p[:max_len]
                buf, size = [], 0
    if buf:
        p = " ".join(buf)
        if keep_paragraph(p, min_len, max_len):
            yield p


class Dedup:
    def __init__(self, bits=1 << 29):
        self.mask = bits - 1
        self.data = bytearray(bits >> 3)

    def seen(self, text):
        h = zlib.crc32(text.encode("utf-8", "ignore")) & self.mask
        i, b = h >> 3, 1 << (h & 7)
        if self.data[i] & b:
            return True
        self.data[i] |= b
        return False


def write_prose(inputs, out_dir, dedup, shard_chars, max_chars, max_len):
    shards, total, skipped, idx = [], 0, 0, 0
    buf, buf_len = [], 0

    def flush():
        nonlocal buf, buf_len, idx
        if not buf:
            return
        p = out_dir / f"prose_{idx:03d}.txt"
        p.write_text("\n\n".join(buf), encoding="utf-8")
        shards.append((p, buf_len))
        idx += 1
        buf, buf_len = [], 0

    for path in inputs:
        path = Path(path)
        if not path.exists():
            print(f"skip (нет файла): {path}")
            continue
        print(f"reading {path} ...", flush=True)
        for para in iter_paragraphs(path, max_len=max_len):
            if dedup.seen(para):
                skipped += 1
                continue
            buf.append(para)
            buf_len += len(para) + 2
            total += len(para) + 2
            if buf_len >= shard_chars:
                flush()
            if max_chars and total >= max_chars:
                flush()
                return shards, total, skipped
    flush()
    return shards, total, skipped


def write_qa(path, chars, rng, chunk_pairs=300, wiki_path=None, wiki_share=0.4):
    written = 0
    wiki_used = 0
    wiki = wiki_qa_pairs(wiki_path) if wiki_path else None
    if wiki_path:
        pool = qa_gen.init_words(wiki_path)
        print(f"qa: word pool {pool:,} words from {Path(wiki_path).name}", flush=True)
    with open(path, "w", encoding="utf-8") as f:
        while written < chars:
            block = to_training_text(qa_gen.corpus_chat(rng, chunk_pairs))
            f.write(block)
            written += len(block)
            if wiki is None:
                continue
            need = int(len(block) * wiki_share / (1 - wiki_share))
            got, buf = 0, []
            while got < need:
                try:
                    q, a = next(wiki)
                except StopIteration:
                    wiki = None
                    break
                line = f"<вопрос>{q}\n<ответ>{a}\n"
                buf.append(line)
                got += len(line)
                wiki_used += 1
            if buf:
                f.write("".join(buf))
                written += got
    return written, wiki_used


def interleave(shards, qa_path, qa_chars, total_prose, out_path, seed=0):
    rng = random.Random(seed)
    order = list(range(len(shards)))
    rng.shuffle(order)
    ratio = qa_chars / total_prose if total_prose else 0
    used = 0

    with open(out_path, "w", encoding="utf-8") as out, open(qa_path, "r", encoding="utf-8") as qa:
        qa_left = qa_chars
        for i in order:
            p, _ = shards[i]
            text = p.read_text(encoding="utf-8")
            out.write(text)
            out.write("\n\n")

            take = int(len(text) * ratio)
            if qa_left <= 0 or take <= 0:
                continue
            take = min(take, qa_left)
            block = qa.read(take)
            if block:
                cut = block.rfind("\n")
                if cut > 0:
                    block = block[: cut + 1]
                out.write(block)
                out.write("\n\n")
                qa_left -= len(block)
                used += len(block)

        while qa_left > 0:
            block = qa.read(min(4_000_000, qa_left))
            if not block:
                break
            out.write(block)
            qa_left -= len(block)
            used += len(block)
    return used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", default="data")
    ap.add_argument("--qa-share", type=float, default=0.10)
    ap.add_argument("--max-gb", type=float, default=0.0)
    ap.add_argument("--shard-mb", type=int, default=200)
    ap.add_argument("--max-para", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hq-inputs", nargs="*", default=None,
                    help="источники HQ-корпуса для cooldown (Википедия, Викитека)")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    max_chars = int(args.max_gb * 1e9) if args.max_gb else 0
    shard_chars = args.shard_mb * 1_000_000

    print(
        f"сборка: {len(args.inputs)} источник(ов), "
        f"лимит {args.max_gb or 'без лимита'} ГБ, Q&A {args.qa_share:.0%}",
        flush=True,
    )

    shards, prose_chars, skipped = write_prose(
        args.inputs, out_dir, Dedup(), shard_chars, max_chars, args.max_para
    )
    print(f"prose: {prose_chars / 1e9:.2f}G chars, дублей выкинуто: {skipped:,}", flush=True)

    qa_chars = int(prose_chars * args.qa_share / (1 - args.qa_share)) if args.qa_share else 0
    qa_path = out_dir / "_qa.txt"
    if qa_chars:
        wiki_src = next((p for p in args.inputs if "wiki" in str(p).lower()), None)
        made, wiki_used = write_qa(qa_path, qa_chars, rng, wiki_path=wiki_src)
        if wiki_src:
            print(f"qa:    + {wiki_used:,} определений из {Path(wiki_src).name}", flush=True)
        print(f"qa:    {made / 1e9:.2f}G chars", flush=True)

    final = out_dir / "corpus.txt"
    if qa_chars:
        used = interleave(shards, qa_path, qa_chars, prose_chars, final, args.seed)
    else:
        used = 0
        with open(final, "w", encoding="utf-8") as f:
            for i in rng.sample(range(len(shards)), len(shards)):
                f.write(shards[i][0].read_text(encoding="utf-8") + "\n\n")

    total_chars = prose_chars + used
    size_gb = final.stat().st_size / 1e9
    print(f"итог:  {size_gb:.2f} GB на диске, {total_chars / 1e9:.2f}G символов -> {final}", flush=True)
    print(f"токенов (оценка): {total_chars / CHARS_PER_TOKEN / 1e9:.2f}B", flush=True)
    if total_chars and used:
        print(f"доля Q&A: {used / total_chars:.0%}", flush=True)

    if args.hq_inputs:
        hq_dir = out_dir / "hq"
        hq_dir.mkdir(exist_ok=True)
        hq_shards, hq_prose, _ = write_prose(
            args.hq_inputs, hq_dir, Dedup(), shard_chars, max_chars, args.max_para
        )
        hq_qa_chars = int(hq_prose * args.qa_share / (1 - args.qa_share)) if args.qa_share else 0
        hq_qa_path = hq_dir / "_qa.txt"
        hq_rng = random.Random(args.seed + 7)
        if hq_qa_chars:
            hq_wiki = next((p for p in args.hq_inputs if "wiki" in str(p).lower()), None)
            write_qa(hq_qa_path, hq_qa_chars, hq_rng, wiki_path=hq_wiki)
        hq_final = out_dir / "corpus_hq.txt"
        if hq_qa_chars:
            hq_used = interleave(hq_shards, hq_qa_path, hq_qa_chars, hq_prose, hq_final, args.seed + 7)
        else:
            hq_used = 0
            with open(hq_final, "w", encoding="utf-8") as f:
                for i in hq_rng.sample(range(len(hq_shards)), len(hq_shards)):
                    f.write(hq_shards[i][0].read_text(encoding="utf-8") + "\n\n")
        hq_total = hq_prose + hq_used
        hq_share = (hq_used / hq_total) if hq_total else 0
        print(
            f"hq:    {hq_final.stat().st_size / 1e9:.2f} GB на диске, "
            f"{hq_total / 1e9:.2f}G символов -> {hq_final}, Q&A {hq_share:.0%}",
            flush=True,
        )
        if hq_qa_path.exists():
            hq_qa_path.unlink()
        for p, _ in hq_shards:
            p.unlink()

    if qa_path.exists():
        qa_path.unlink()
    for p, _ in shards:
        p.unlink()


if __name__ == "__main__":
    main()
