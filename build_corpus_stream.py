"""Потоковая сборка финального 7B-корпуса 0.1 из уже отфильтрованных data_raw/*.txt.

Пишет сразу corpus.txt и corpus_hq.txt, без временных 200MB-шардов (экономит ~45 ГБ диска).
Q&A (10%) генерируется во временный файл и подмешивается равномерно по блокам.

Запуск:
    python build_corpus_stream.py --raw-dir data_raw --out work_full \
        --target-chars 22000000000 --qa-share 0.10
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from make_corpus_big import write_qa  # noqa: E402

BLOCK_CHARS = 8_000_000


def log(msg: str):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def raw_chars(raw_dir: Path, name: str, default: int) -> int:
    fp = raw_dir / f"{name}.done.json"
    if fp.exists():
        try:
            return int(json.loads(fp.read_text(encoding="utf-8")).get("chars", default))
        except Exception:
            pass
    return default


def build_one(out_path: Path, qa_path: Path, prose: list[tuple[str, Path, int]], qa_share: float, rng_seed: int, wiki_path: Path | None):
    prose_total = sum(cap for _, _, cap in prose)
    qa_chars = int(prose_total * qa_share / (1 - qa_share)) if qa_share else 0
    log(f"{out_path.name}: prose {prose_total / 1e9:.2f}G chars, Q&A {qa_chars / 1e9:.2f}G chars -> {qa_path.name}")
    t0 = time.time()
    if qa_chars:
        rng = random.Random(rng_seed)
        made, wiki_used = write_qa(qa_path, qa_chars, rng, wiki_path=str(wiki_path) if wiki_path and wiki_path.exists() else None)
        log(f"{out_path.name}: Q&A готов {made / 1e9:.2f}G chars (wiki {wiki_used:,}) за {(time.time() - t0) / 60:.1f} мин")
    ratio = (qa_chars / prose_total) if prose_total else 0.0

    out = open(out_path, "wb", buffering=8 * 1024 * 1024)
    qaf = open(qa_path, "r", encoding="utf-8") if qa_chars else None
    qa_left = qa_chars
    total_written = 0

    def emit_block(text: str, out_file, qa_file, qa_rem: int):
        nonlocal total_written
        if not text:
            return qa_rem
        out_file.write(text.encode("utf-8"))
        total_written += len(text)
        if qa_file is not None and qa_rem > 0 and ratio > 0:
            need = min(qa_rem, int(len(text) * ratio))
            if need > 0:
                block = qa_file.read(need)
                if block:
                    cut = block.rfind("\n")
                    if cut > 0:
                        block = block[: cut + 1]
                    out_file.write(block.encode("utf-8"))
                    total_written += len(block)
                    qa_rem -= len(block)
        return qa_rem

    try:
        for name, path, cap in prose:
            if not path.exists():
                log(f"  пропуск {name}: нет файла {path}")
                continue
            read_chars = 0
            buf: list[str] = []
            blen = 0
            last = time.time()
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    p = line.strip()
                    if not p:
                        continue
                    add = len(p) + 2
                    if read_chars + add > cap:
                        break
                    buf.append(p)
                    read_chars += add
                    blen += add
                    if blen >= BLOCK_CHARS:
                        text = "\n\n".join(buf) + "\n\n"
                        qa_left = emit_block(text, out, qaf, qa_left)
                        buf, blen = [], 0
                        now = time.time()
                        if now - last >= 20:
                            log(f"  {out_path.name}: {name} {read_chars / 1e9:.2f}/{cap / 1e9:.2f}G, всего {total_written / 1e9:.2f}G, файл {out.tell() / 1e9:.2f} GB")
                            last = now
                if buf:
                    text = "\n\n".join(buf) + "\n\n"
                    qa_left = emit_block(text, out, qaf, qa_left)
            log(f"  {out_path.name}: источник {name} добавлен: {read_chars / 1e9:.2f}G chars")
        if qaf is not None and qa_left > 0:
            while qa_left > 0:
                block = qaf.read(min(4_000_000, qa_left))
                if not block:
                    break
                out.write(block.encode("utf-8"))
                total_written += len(block)
                qa_left -= len(block)
        out.flush()
    finally:
        try:
            out.close()
        except Exception:
            pass
        if qaf is not None:
            try:
                qaf.close()
            except Exception:
                pass
        if qa_path.exists():
            qa_path.unlink()

    dt = time.time() - t0
    info = {"chars": total_written, "bytes": out_path.stat().st_size, "seconds": round(dt, 1)}
    log(f"{out_path.name}: ГОТОВО {total_written / 1e9:.2f}G chars, {out_path.stat().st_size / 1e9:.2f} GB за {dt / 60:.1f} мин")
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data_raw")
    ap.add_argument("--out", default="work_full")
    ap.add_argument("--target-chars", type=int, default=22_000_000_000)
    ap.add_argument("--qa-share", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    T = args.target_chars
    if not list(raw_dir.glob("web*.txt")) or not list(raw_dir.glob("wiki*.txt")) or not list(raw_dir.glob("books*.txt")):
        raise SystemExit("нет data_raw/web*.txt|wiki*.txt|books*.txt — сначала fetch_fast.py")

    def collect(prefix: str, total_cap: int):
        parts = []
        rem = total_cap
        for p in sorted(raw_dir.glob(f"{prefix}*.txt")):
            if rem <= 0:
                break
            c = min(raw_chars(raw_dir, p.stem, rem), rem)
            if c > 0:
                parts.append((p.stem, p, c))
                rem -= c
        return parts

    web_parts = collect("web", int(T * 0.66))
    wiki_parts = collect("wiki", int(T * 0.12))
    book_parts = collect("books", int(T * 0.12))
    wiki_main = sorted(raw_dir.glob("wiki*.txt"))
    wiki_for_qa = wiki_main[0] if wiki_main else None
    log(
        f"цель {T / 1e9:.1f}G chars; сырьё: web {sum(c for _, _, c in web_parts) / 1e9:.2f}G "
        f"({len(web_parts)} файлов), wiki {sum(c for _, _, c in wiki_parts) / 1e9:.2f}G, "
        f"books {sum(c for _, _, c in book_parts) / 1e9:.2f}G"
    )

    main_info = build_one(
        out_dir / "corpus.txt",
        out_dir / "_qa_main.tmp",
        [(f"web:{n}", p, c) for n, p, c in web_parts]
        + [(f"wiki:{n}", p, c) for n, p, c in wiki_parts]
        + [(f"books:{n}", p, c) for n, p, c in book_parts],
        args.qa_share, args.seed, wiki_for_qa,
    )
    hq_info = build_one(
        out_dir / "corpus_hq.txt",
        out_dir / "_qa_hq.tmp",
        [(f"wiki:{n}", p, c) for n, p, c in wiki_parts]
        + [(f"books:{n}", p, c) for n, p, c in book_parts],
        args.qa_share, args.seed + 7, wiki_for_qa,
    )
    (out_dir / "corpus_status.json").write_text(
        json.dumps({"main": main_info, "hq": hq_info}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log("СБОРКА КОРПУСА ЗАВЕРШЕНА")


if __name__ == "__main__":
    main()
