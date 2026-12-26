"""Обучение 0.1 на нескольких GPU (DDP + bf16), в т.ч. 8x AMD MI300X (ROCm).

Запуск:
    torchrun --nproc_per_node=8 pretrain_ddp.py \
        --data work/tokens.npy --out work --preset 0.1 \
        --steps 26700 --seq 1024 --micro-batch 8 --grad-accum 4 \
        --lr 3e-4 --save-every 250

Требует: tokens.npy и bpe.json в --out (готовит prepare_tokens.py).
"""

import argparse
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from model import LowLLM, PRESETS


def is_dist():
    return dist.is_available() and dist.is_initialized()


def maybe_init_dist():
    if not dist.is_available():
        return
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)


def rank():
    return dist.get_rank() if is_dist() else 0


def world():
    return dist.get_world_size() if is_dist() else 1


def compute_lr(step, args, decay_start, end_lr_frac):
    """WSD: warmup -> stable lr до decay_start -> линейный спад; cosine — прежний график."""
    warm = min(1.0, (step + 1) / max(1, args.warmup))
    if args.schedule == "wsd":
        if step < decay_start:
            return args.lr * warm
        span = max(1, args.steps - decay_start)
        frac = min(1.0, (step - decay_start + 1) / span)
        return args.lr * warm * (1.0 - (1.0 - end_lr_frac) * frac)
    cosine = end_lr_frac + (1 - end_lr_frac) * 0.5 * (
        1 + math.cos(math.pi * step / max(1, args.steps))
    )
    return args.lr * warm * cosine


def build_optimizer(model, lr, wd):
    """AdamW: weight decay только на матрицы; эмбеддинг (tok.weight) и нормы — без wd."""
    decay_params, no_decay_params = [], []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or pname == "tok.weight":
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": wd},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="work/tokens.npy")
    ap.add_argument("--out", default="work")
    ap.add_argument("--preset", default="0.1", choices=sorted(PRESETS))
    ap.add_argument("--steps", type=int, default=26700)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--vocab", type=int, default=16384)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--max-tokens", type=int, default=0, help="остановиться после N токенов")
    ap.add_argument("--resume", action="store_true", help="продолжить с model.pt, если он есть")
    ap.add_argument("--hq-data", default="", help="HQ-токены для cooldown (по умолчанию tokens_hq.npy рядом с --data)")
    ap.add_argument("--anneal-from", type=float, default=0.12, help="доля шагов в конце на HQ-данных; 0 — выключить")
    ap.add_argument("--schedule", default="wsd", choices=["wsd", "cosine"],
                    help="wsd (по умолчанию): stable lr до cooldown -> линейный спад; cosine — прежнее расписание")
    ap.add_argument("--decay-frac", type=float, default=0.12,
                    help="доля шагов на линейный спад lr в WSD, если cooldown-HQ не используется")
    args = ap.parse_args()

    maybe_init_dist()

    if is_dist():
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    if is_dist() and rank() == 0 or not is_dist():
        print(f"device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}", flush=True)
        if device.type == "cuda":
            try:
                props = torch.cuda.get_device_properties(0)
                print(f"gpu: {props.name}, {props.total_memory / 2**30:.0f} GB vram", flush=True)
            except Exception:
                pass
        print(f"world: {world()}, torch {torch.__version__}, rocm={torch.version.hip is not None}" if hasattr(torch.version, "hip") else f"world: {world()}, torch {torch.__version__}", flush=True)

    cfg = dict(PRESETS[args.preset])
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"нет токенов: {data_path} (сначала prepare_tokens.py)")
    arr = np.load(data_path, mmap_mode="r")
    n_tokens = len(arr)
    print(f"tokens: {n_tokens / 1e9:.2f}B in {data_path}", flush=True) if rank() == 0 else None

    hq_arr = None
    hq_n = 0
    hq_path = Path(args.hq_data) if args.hq_data else data_path.with_name("tokens_hq.npy")
    if args.anneal_from > 0 and hq_path.exists():
        hq_arr = np.load(hq_path, mmap_mode="r")
        hq_n = max(1, len(hq_arr) - args.seq - 1)
        if rank() == 0 or not is_dist():
            print(
                f"hq: {len(hq_arr) / 1e9:.2f}B tokens in {hq_path} "
                f"(cooldown last {args.anneal_from:.0%})",
                flush=True,
            )
    elif args.anneal_from > 0 and (rank() == 0 or not is_dist()):
        print(f"hq: {hq_path} не найден — обучение без cooldown", flush=True)
    use_anneal = hq_arr is not None and args.anneal_from > 0

    model = LowLLM(vocab=args.vocab, seq_len=args.seq, dropout=0.0, **cfg).to(device)
    raw_model = model
    if rank() == 0 or not is_dist():
        print(f"params: {model.count_params():,}", flush=True)
    if is_dist():
        model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)

    opt = build_optimizer(raw_model, args.lr, args.wd)

    ck_path = out / "model.pt"
    step0 = 0
    tokens_seen = 0
    if args.resume and ck_path.exists():
        ck = torch.load(ck_path, map_location=device)
        raw_model.load_state_dict(ck["state_dict"])
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        step0 = int(ck.get("step", 0))
        tokens_seen = int(ck.get("tokens_seen", 0))
        if rank() == 0:
            print(f"resumed from step {step0}, tokens_seen {tokens_seen / 1e9:.2f}B", flush=True)

    tokens_per_step = args.micro_batch * args.grad_accum * args.seq * world()
    if args.max_tokens:
        args.steps = min(args.steps, step0 + max(1, args.max_tokens // tokens_per_step))
    if rank() == 0 or not is_dist():
        print(f"step: {tokens_per_step:,} tokens, run to step {args.steps}", flush=True)

    anneal_start = int(round(args.steps * (1 - args.anneal_from))) if use_anneal else None
    end_lr_frac = args.min_lr_frac if not use_anneal else 0.0
    decay_start = anneal_start if anneal_start is not None else int(round(args.steps * (1 - args.decay_frac)))
    if rank() == 0 or not is_dist():
        if use_anneal:
            print(f"anneal: steps {anneal_start}..{args.steps} on HQ data, lr -> 0", flush=True)
        if args.schedule == "wsd":
            print(
                f"schedule: WSD, stable lr до шага {decay_start}, затем линейный спад "
                f"{args.lr:.1e} -> {args.lr * end_lr_frac:.1e}",
                flush=True,
            )
        else:
            print(f"schedule: cosine, min lr frac {end_lr_frac}", flush=True)

    use_bf16 = device.type == "cuda" and (torch.cuda.is_bf16_supported() if hasattr(torch.cuda, "is_bf16_supported") else False)
    print(f"bf16: {use_bf16}", flush=True) if rank() == 0 else None

    rng = np.random.default_rng(args.seed + rank())
    n = max(1, n_tokens - args.seq - 1)
    t0 = time.time()
    t_log = t0
    loss_acc = 0.0
    loss_cnt = 0

    for step in range(step0, args.steps):
        lr = compute_lr(step, args, decay_start, end_lr_frac)
        for g in opt.param_groups:
            g["lr"] = lr

        if anneal_start is not None and step >= anneal_start:
            cur_arr, cur_n = hq_arr, hq_n
        else:
            cur_arr, cur_n = arr, n

        opt.zero_grad(set_to_none=True)
        micro_loss = 0.0
        for _ in range(args.grad_accum):
            idx = rng.integers(0, cur_n, size=args.micro_batch)
            x = np.stack([np.asarray(cur_arr[j: j + args.seq]) for j in idx]).astype(np.int64)
            y = np.stack([np.asarray(cur_arr[j + 1: j + args.seq + 1]) for j in idx]).astype(np.int64)
            x = torch.from_numpy(x).to(device, non_blocking=True)
            y = torch.from_numpy(y).to(device, non_blocking=True)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(x)
                loss = torch.nn.functional.cross_entropy(logits.view(-1, args.vocab), y.view(-1))
            (loss / args.grad_accum).backward()
            micro_loss += loss.item() / args.grad_accum

        if args.clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()

        tokens_seen += tokens_per_step
        loss_acc += micro_loss
        loss_cnt += 1

        if step % args.log_every == 0 and (rank() == 0 or not is_dist()):
            el = time.time() - t0
            avg = loss_acc / max(1, loss_cnt)
            tok_s = tokens_per_step * max(1, step - step0) / max(1e-6, el)
            vram = ""
            if device.type == "cuda":
                vram = f" vram {torch.cuda.max_memory_allocated() / 2**30:.1f}G"
            print(
                f"step {step:6d} loss {avg:.3f} lr {lr:.2e} "
                f"{tokens_seen / 1e9:.2f}B tok {tok_s:,.0f} tok/s el {el:5.0f}s{vram}",
                flush=True,
            )
            loss_acc = 0.0
            loss_cnt = 0

        if (step + 1) % args.save_every == 0:
            if rank() == 0 or not is_dist():
                torch.save(
                    {
                        "state_dict": raw_model.state_dict(),
                        "step": step + 1,
                        "tokens_seen": tokens_seen,
                        "optimizer": opt.state_dict(),
                        "config": dict(cfg, seq_len=args.seq, vocab=args.vocab),
                    },
                    ck_path,
                )
                print(f"  saved {ck_path}", flush=True)
            if is_dist():
                dist.barrier()

    if rank() == 0 or not is_dist():
        torch.save(
            {
                "state_dict": raw_model.state_dict(),
                "step": args.steps,
                "tokens_seen": tokens_seen,
                "optimizer": opt.state_dict(),
                "config": dict(cfg, seq_len=args.seq, vocab=args.vocab),
            },
            ck_path,
        )
        print(f"done: {ck_path}, tokens_seen {tokens_seen / 1e9:.2f}B, {(time.time() - t0) / 60:.0f} min", flush=True)
    if is_dist():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
