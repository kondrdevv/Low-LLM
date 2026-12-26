"""Корпус -> токены для 0.1.

Обучает (или загружает) BPE-16k и кодирует corpus.txt в tokens.npy (uint16).
Запускается локально, до аренды GPU:

    python prepare_tokens.py --data data/corpus.txt --out work --workers 16
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np

from bpe import BPE

CHUNK_CHARS = 3_000_000


def split_file(data_path, parts, work_dir):
    """Режет файл на части по границам абзацев, не читая его целиком."""
    work_dir = Path(work_dir)
    size = Path(data_path).stat().st_size
    targets = [size * i // parts for i in range(1, parts)]
    paths = []
    with open(data_path, "rb") as src:
        start = 0
        for i, target in enumerate(targets):
            src.seek(target)
            src.readline()
            while True:
                line = src.readline()
                if not line or line.strip() == b"":
                    break
            end = src.tell()
            p = work_dir / f"_part_{i:02d}.txt"
            with open(p, "wb") as dst:
                src.seek(start)
                dst.write(src.read(end - start))
            paths.append(p)
            start = end
    p = work_dir / f"_part_{len(targets):02d}.txt"
    with open(data_path, "rb") as src:
        src.seek(start)
        p.write_bytes(src.read())
    paths.append(p)
    return paths


def _encode_part(job):
    part_path, tok_path, work_dir, tag = job
    tok = BPE.load(tok_path)
    work_dir = Path(work_dir)
    made = []
    idx = 0
    with open(part_path, "r", encoding="utf-8", errors="ignore") as f:
        buf = ""
        while True:
            block = f.read(CHUNK_CHARS)
            if not block:
                break
            buf += block
            cut = buf.rfind("\n\n")
            if cut < 0:
                continue
            piece, buf = buf[: cut + 2], buf[cut + 2:]
            out = work_dir / f"{tag}_{idx:05d}.npy"
            np.save(out, tok.encode_to_array(piece))
            made.append(out)
            idx += 1
    if buf.strip():
        out = work_dir / f"{tag}_{idx:05d}.npy"
        np.save(out, tok.encode_to_array(buf))
        made.append(out)
    os.unlink(part_path)
    return [str(p) for p in made]


def encode_corpus(data_path, tok_path, work_dir, workers=2):
    work_dir = Path(work_dir)
    t0 = time.time()
    total_chars = Path(data_path).stat().st_size
    parts = split_file(data_path, max(1, workers), work_dir)
    print(f"split: {len(parts)} part(s), {total_chars / 1e9:.2f} GB, {time.time() - t0:.0f}s", flush=True)

    jobs = [(str(p), str(tok_path), str(work_dir), f"p{i:02d}") for i, p in enumerate(parts)]

    t0 = time.time()
    if workers > 1:
        try:
            import multiprocessing as mp
            methods = mp.get_all_start_methods()
            method = "fork" if "fork" in methods else "spawn"
            ctx = mp.get_context(method)
            with ctx.Pool(workers) as pool:
                chunks = pool.map(_encode_part, jobs)
            print(f"encoded in {workers} processes ({method})", flush=True)
        except Exception as e:
            print(f"parallel unavailable ({e}), single process", flush=True)
            chunks = [_encode_part(j) for j in jobs]
    else:
        chunks = [_encode_part(j) for j in jobs]

    shards = [p for group in chunks for p in group]
    dt = time.time() - t0
    print(
        f"encoded {total_chars / 1e9:.2f} GB in {dt / 60:.0f} min "
        f"({total_chars / 1e6 / max(dt, 1e-6):.2f}M chars/s)",
        flush=True,
    )
    return shards


def assemble(shards, final_path):
    total = sum(int(np.load(p, mmap_mode="r").shape[0]) for p in shards)
    arr = np.lib.format.open_memmap(final_path, mode="w+", dtype=np.uint16, shape=(total,))
    off = 0
    for p in shards:
        part = np.load(p, mmap_mode="r")
        arr[off: off + part.shape[0]] = part
        off += part.shape[0]
        del part
        os.unlink(p)
    arr.flush()
    del arr
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/corpus.txt")
    ap.add_argument("--out", default="work")
    ap.add_argument("--vocab", type=int, default=16384)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sample-chars", type=int, default=30_000_000)
    ap.add_argument("--max-words", type=int, default=80_000)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--tok", default="", help="готовый bpe.json (например, от основного корпуса)")
    ap.add_argument("--tokens-name", default="tokens", help="имя выходного файла без .npy")
    args = ap.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"нет корпуса: {data_path}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.tok:
        tok_path = Path(args.tok)
        if not tok_path.exists():
            raise SystemExit(f"нет словаря: {tok_path}")
        tok = BPE.load(tok_path)
        print(f"vocab: {len(tok.vocab):,} (loaded {tok_path})", flush=True)
    else:
        tok_path = out / "bpe.json"
        if tok_path.exists():
            tok = BPE.load(tok_path)
            print(f"vocab: {len(tok.vocab):,} (loaded {tok_path})", flush=True)
        else:
            with open(data_path, "r", encoding="utf-8", errors="ignore") as f:
                sample = f.read(args.sample_chars)
            t0 = time.time()
            tok = BPE.train(
                sample,
                vocab_size=args.vocab,
                max_words=args.max_words,
                sample_chars=args.sample_chars,
                log=print,
            )
            tok.save(tok_path)
            print(f"vocab: {len(tok.vocab):,} (trained in {time.time() - t0:.0f}s)", flush=True)

    final = out / f"{args.tokens_name}.npy"
    if final.exists() and not args.force:
        total = int(np.load(final, mmap_mode="r").shape[0])
        print(f"tokens: already there — {total / 1e6:.1f}M -> {final}", flush=True)
        return

    chars = data_path.stat().st_size
    shards = encode_corpus(data_path, tok_path, out, workers=args.workers)
    total = assemble(shards, final)
    print(
        f"tokens: {total / 1e6:.1f}M -> {final} "
        f"({chars / 1e9:.2f} GB text, {chars / max(total, 1):.2f} bytes/token)",
        flush=True,
    )


if __name__ == "__main__":
    main()
