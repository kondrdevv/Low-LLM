import argparse
import math
import random
import os
import time
from pathlib import Path

import numpy as np
import torch

from bpe import BPE
from model import LowLLM, PRESETS

CHUNK_CHARS = 3_000_000


# ------------------------------------------------------------------ нарезка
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


# ------------------------------------------------------------------ кодирование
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
            ctx = mp.get_context("fork")
            with ctx.Pool(workers) as pool:
                chunks = pool.map(_encode_part, jobs)
            print(f"encoded in {workers} processes", flush=True)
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
    ap.add_argument("--out", default="/content/drive/MyDrive/low-llm-06")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--preset", default="0.0.6", choices=sorted(PRESETS))
    ap.add_argument("--layers", type=int, default=0)
    ap.add_argument("--heads", type=int, default=0)
    ap.add_argument("--dim", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--backup-dir", default="", help="куда копировать чекпойнт (Drive)")
    ap.add_argument("--max-chars", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = dict(PRESETS[args.preset])
    if args.layers:
        cfg["n_layer"] = args.layers
    if args.heads:
        cfg["n_head"] = args.heads
    if args.dim:
        cfg["dim"] = args.dim

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"нет корпуса: {data_path}")
    chars = data_path.stat().st_size
    print(f"corpus: {chars / 1e9:.2f} GB, device: {device}", flush=True)
    print(f"model:  {cfg['n_layer']}x{cfg['dim']} h{cfg['n_head']} seq {args.seq}", flush=True)

    tok_path = out / "bpe.json"
    if tok_path.exists():
        tok = BPE.load(tok_path)
        print(f"vocab: {len(tok.vocab)} (loaded)", flush=True)
    else:
        with open(data_path, "r", encoding="utf-8", errors="ignore") as f:
            head = f.read(2_000_000)
        tok = BPE.train(head, vocab_size=args.vocab)
        tok.save(tok_path)
        print(f"vocab: {len(tok.vocab)} (trained)", flush=True)

    # ключ кэша: размер корпуса + словарь + длина окна
    import hashlib
    tok_digest = hashlib.md5(tok_path.read_bytes()).hexdigest()[:8]
    key = f"{chars}_{tok_digest}_{args.seq}"
    arr_path = out / f"tokens_{key}.npy"
    if arr_path.exists():
        arr = np.load(arr_path, mmap_mode="r")
        print(f"tokens: loaded {len(arr) / 1e6:.2f}M", flush=True)
    else:
        shards = encode_corpus(data_path, tok_path, out, workers=args.workers)
        total = assemble(shards, arr_path)
        arr = np.load(arr_path, mmap_mode="r")
        print(f"tokens: {total / 1e6:.2f}M saved to {arr_path}", flush=True)

    model = LowLLM(len(tok.vocab), seq_len=args.seq, **cfg).to(device)
    print(f"params: {model.count_params():,}", flush=True)

    ck_path = out / "model.pt"
    step0 = 0
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    if ck_path.exists():
        ck = torch.load(ck_path, map_location=device)
        model.load_state_dict(ck["state_dict"])
        step0 = ck["step"]
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
            print(f"resumed from step {step0} (with optimizer)", flush=True)
        else:
            print(f"resumed from step {step0} (optimizer reset)", flush=True)

    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    warm = 500
    n = len(arr) - args.seq - 2
    if n <= 0:
        raise SystemExit("корпус меньше одного окна")
    t0 = time.time()

    for step in range(step0, args.steps):
        lr = args.lr * min(1.0, (step + 1) / warm) * (
            0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        )
        for g in opt.param_groups:
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        for _ in range(args.grad_accum):
            idx = np.random.randint(0, n, size=args.batch)
            x = torch.from_numpy(
                np.stack([np.asarray(arr[j: j + args.seq]) for j in idx]).astype(np.int64)
            ).to(device)
            y = torch.from_numpy(
                np.stack([np.asarray(arr[j + 1: j + args.seq + 1]) for j in idx]).astype(np.int64)
            ).to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = torch.nn.functional.cross_entropy(
                    logits.view(-1, len(tok.vocab)), y.view(-1)
                ) / args.grad_accum
            scaler.scale(loss).backward()
            total_loss += loss.item()

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step % 25 == 0:
            el = time.time() - t0
            msg = f"step {step:6d} loss {total_loss:.3f} lr {lr:.2e} {el:6.0f}s"
            if use_amp:
                msg += f" vram {torch.cuda.max_memory_allocated() / 2**30:.1f}G"
            print(msg, flush=True)

        if step % args.save_every == args.save_every - 1:
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "step": step + 1,
                    "optimizer": opt.state_dict(),
                    "config": dict(cfg, seq_len=args.seq),
                },
                ck_path,
            )
            # страховочная копия на Drive: локальный диск Colab умирает вместе с сессией
            if args.backup_dir:
                try:
                    import shutil
                    Path(args.backup_dir).mkdir(parents=True, exist_ok=True)
                    shutil.copy2(ck_path, Path(args.backup_dir) / "model.pt")
                except Exception as e:
                    print(f"backup failed: {e}", flush=True)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "step": args.steps,
            "optimizer": opt.state_dict(),
            "config": dict(cfg, seq_len=args.seq),
        },
        ck_path,
    )
    tok.save(tok_path)
    print("done", flush=True)


if __name__ == "__main__":
    main()
