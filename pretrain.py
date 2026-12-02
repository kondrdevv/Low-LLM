import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from bpe import BPE
from model import LowLLM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/corpus.txt")
    ap.add_argument("--out", default="/content/drive/MyDrive/low-llm")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--save-every", type=int, default=250)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    text = Path(args.data).read_text(encoding="utf-8", errors="ignore")
    print(f"corpus: {len(text) / 1e6:.1f}M chars, device: {device}", flush=True)

    tok_path = out / "bpe.json"
    if tok_path.exists():
        tok = BPE.load(tok_path)
    else:
        tok = BPE.train(text[:2_000_000], vocab_size=args.vocab)
        tok.save(tok_path)
    print(f"vocab: {len(tok.vocab)}", flush=True)

    arr_path = out / f"tokens_{args.seq}.npy"
    if arr_path.exists():
        arr = np.load(arr_path)
        print(f"tokens: loaded {len(arr) / 1e6:.2f}M", flush=True)
    else:
        ids = tok.encode(text)
        arr = np.array(ids, dtype=np.uint16)
        np.save(arr_path, arr)
        print(f"tokens: {len(arr) / 1e6:.2f}M, saved {arr_path}", flush=True)

    model = LowLLM(len(tok.vocab), seq_len=args.seq).to(device)
    print(f"params: {model.count_params():,}", flush=True)

    ck_path = out / "model.pt"
    step0 = 0
    if ck_path.exists():
        ck = torch.load(ck_path, map_location=device)
        model.load_state_dict(ck["state_dict"])
        step0 = ck["step"]
        print(f"resumed from step {step0}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    warm = 500
    n = len(arr) - args.seq - 2
    t0 = time.time()

    for step in range(step0, args.steps):
        lr = args.lr * min(1.0, (step + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        idx = np.random.randint(0, n, size=args.batch)
        x = torch.from_numpy(np.stack([arr[j:j + args.seq] for j in idx]).astype(np.int64)).to(device)
        y = torch.from_numpy(np.stack([arr[j + 1:j + args.seq + 1] for j in idx]).astype(np.int64)).to(device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits.view(-1, len(tok.vocab)), y.view(-1))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if step % 25 == 0:
            el = time.time() - t0
            print(f"step {step:6d} loss {loss.item():.3f} lr {lr:.2e} {el:6.0f}s", flush=True)
        if step % args.save_every == args.save_every - 1:
            torch.save({"state_dict": model.state_dict(), "step": step + 1}, ck_path)

    torch.save({"state_dict": model.state_dict(), "step": args.steps}, ck_path)
    tok.save(tok_path)
    print("done", flush=True)


if __name__ == "__main__":
    main()
