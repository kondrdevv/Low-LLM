import argparse
from pathlib import Path
from collections import Counter

import torch

from bpe import BPE
from model import LowLLM
from calc import CalcInjector, render


def load(ckpt_dir):
    ckpt_dir = Path(ckpt_dir)
    tok = BPE.load(ckpt_dir / "bpe.json")
    for name in ("model_weights_sft.pt", "model_weights.pt", "model.pt"):
        path = ckpt_dir / name
        if path.exists():
            ck = torch.load(path, map_location="cpu")
            model = LowLLM.from_checkpoint(ck).eval()
            return tok, model
    raise SystemExit(f"нет model_weights_sft.pt, model_weights.pt или model.pt в {ckpt_dir}")


@torch.no_grad()
def generate(tok, model, prompt, max_new=120, top_k=40, temp=0.8, penalty=0.6, window=64, greedy=False):
    ids = tok.encode(prompt)
    start = len(ids)
    injector = CalcInjector()
    for _ in range(max_new):
        logits = model(torch.tensor([ids[-model.seq_len:]]))[0, -1].clone()

        if greedy:
            nxt = int(logits.argmax())
        else:
            if ids:
                for t, c in Counter(ids[-window:]).items():
                    logits[t] -= penalty * c

            logits = logits / temp
            if top_k:
                vals, _ = torch.topk(logits, top_k)
                logits[logits < vals[-1]] = -float("inf")

            probs = torch.softmax(logits, dim=-1)
            nxt = int(torch.multinomial(probs, 1))
        ids.append(nxt)

        raw = tok.decode(ids[start:])
        extra = injector.feed(raw)
        if extra:
            ids.extend(tok.encode(extra))
            continue

        if nxt == tok.stoi.get("\n", -1) and len(ids) - start > 400:
            break
    return render(tok.decode(ids))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--prompt", default="Москва — это ")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--penalty", type=float, default=0.6)
    ap.add_argument("--greedy", action="store_true", help="старое поведение для сравнения")
    args = ap.parse_args()

    tok, model = load(args.ckpt)

    if args.greedy:
        print(generate(tok, model, args.prompt, args.n, args.top_k, args.temp, args.penalty, greedy=True))
    else:
        print(generate(tok, model, args.prompt, args.n, args.top_k, args.temp, args.penalty))


if __name__ == "__main__":
    main()
