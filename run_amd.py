"""Оркестратор запуска 0.1 на ноде с AMD GPU (MI300X).

Запускать из папки 0.1 на арендованной машине:

    python run_amd.py --mode env
    python run_amd.py --mode smoke
    python run_amd.py --mode pilot
    python run_amd.py --mode full
    python run_amd.py --mode export

Перед запуском в --out должны лежать tokens.npy и bpe.json (готовятся локально
через prepare_tokens.py).
"""

import argparse
import math
import subprocess
import sys
import time
from pathlib import Path


def sh(cmd):
    print(f"$ {cmd}", flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, shell=True)
    if r.returncode != 0:
        raise SystemExit(f"команда упала (код {r.returncode}): {cmd}")
    print(f"  ok, {time.time() - t0:.0f}s", flush=True)


def env_report():
    import torch

    print(f"torch: {torch.__version__}")
    print(f"hip:   {getattr(torch.version, 'hip', None)}")
    print(f"cuda available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"gpus: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f"  [{i}] {p.name}, {p.total_memory / 2**30:.0f} GB")
        try:
            print(f"bf16: {torch.cuda.is_bf16_supported()}")
        except Exception as e:
            print(f"bf16 check failed: {e}")
    else:
        print("GPU не найден — проверь драйверы ROCm и образ PyTorch")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["env", "smoke", "pilot", "full", "export"], required=True)
    ap.add_argument("--data", default="work/tokens.npy")
    ap.add_argument("--out", default="work")
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--vocab", type=int, default=16384)
    ap.add_argument("--tokens", type=float, default=7e9)
    ap.add_argument("--pilot-tokens", type=float, default=2e8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    if args.mode == "env":
        env_report()
        return

    if args.mode == "export":
        import torch

        ck = torch.load(Path(args.out) / "model.pt", map_location="cpu")
        dst = Path(args.out) / "model_weights.pt"
        torch.save(
            {
                "state_dict": ck["state_dict"],
                "step": ck.get("step"),
                "tokens_seen": ck.get("tokens_seen"),
                "config": ck.get("config"),
            },
            dst,
        )
        print(f"exported: {dst} ({dst.stat().st_size / 2**20:.0f} MB)")
        return

    data = Path(args.data)
    if not data.exists():
        raise SystemExit(f"нет файла токенов: {data}")

    tokens_per_step = args.micro_batch * args.grad_accum * args.seq * args.gpus

    if args.mode == "smoke":
        steps, out = 200, Path(args.out) / "smoke"
        resume = False
    elif args.mode == "pilot":
        steps = max(1, math.ceil(args.pilot_tokens / tokens_per_step))
        out = Path(args.out)
        resume = not args.no_resume
    else:
        steps = math.ceil(args.tokens / tokens_per_step)
        out = Path(args.out)
        resume = not args.no_resume

    cmd = (
        f"{sys.executable} -m torch.distributed.run --standalone "
        f"--nproc_per_node={args.gpus} pretrain_ddp.py "
        f"--data {data} --out {out} --preset 0.1 --vocab {args.vocab} "
        f"--seq {args.seq} --micro-batch {args.micro_batch} "
        f"--grad-accum {args.grad_accum} --lr {args.lr} "
        f"--steps {steps} --save-every {args.save_every} --log-every {args.log_every}"
    )
    if resume and (out / "model.pt").exists():
        cmd += " --resume"
    print(f"mode={args.mode}, steps={steps}, tokens/step={tokens_per_step:,}, total={steps * tokens_per_step / 1e9:.2f}B", flush=True)
    sh(cmd)


if __name__ == "__main__":
    main()
