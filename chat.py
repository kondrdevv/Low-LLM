import os
import sys
import time
from collections import Counter

import torch

from bpe import BPE
from model import LowLLM
from calc import CalcInjector, render

try:
    os.system("")
    os.system("chcp 65001 > nul")
except Exception:
    pass

R = "\x1b[0m"
B = "\x1b[1m"
D = "\x1b[2m"
ACC = "\x1b[38;5;209m"
ACC2 = "\x1b[38;5;216m"
GREY = "\x1b[38;5;245m"
FAINT = "\x1b[38;5;240m"
WHITE = "\x1b[97m"
LINE = "\x1b[38;5;238m"

CKPT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))


def load_checkpoint(folder):
    for name in ("model_weights_sft.pt", "model_weights.pt", "model.pt"):
        path = os.path.join(folder, name)
        if os.path.exists(path):
            return torch.load(path, map_location="cpu")
    raise SystemExit(f"нет model_weights_sft.pt, model_weights.pt или model.pt в {folder}")


tok = BPE.load(f"{CKPT}/bpe.json")
ck = load_checkpoint(CKPT)
model = LowLLM.from_checkpoint(ck).eval()

DEFAULTS = {"temp": 0.7, "top_k": 40, "penalty": 0.6, "n": 120, "greedy": False}
cfg = dict(DEFAULTS)

HELP = f"""{GREY}команды{R}
  {ACC}/set{R} <параметр> <значение>   {FAINT}temp, top_k, penalty, n{R}
  {ACC}/greedy{R}                      {FAINT}включить/выключить argmax{R}
  {ACC}/params{R}                      {FAINT}показать настройки{R}
  {ACC}/reset{R}                       {FAINT}вернуть значения по умолчанию{R}
  {ACC}/clear{R}                       {FAINT}очистить экран{R}
  {ACC}/help{R}                        {FAINT}эта справка{R}
  {ACC}/quit{R}                        {FAINT}выход{R}"""

W = 62


def hr(ch="─"):
    print(f"{LINE}{ch}{'─' * (W - 1)}{R}")


def banner():
    os.system("cls")
    print()
    print(f"  {ACC}{B}◐  Low-LLM{R}  {FAINT}v0.1{R}")
    print(f"  {FAINT}step {ck.get('step', '?')} · {model.count_params():,} params · offline{R}")
    print(f"  {FAINT}разработано Kondr · {ACC2}github.com/kondrdevv{R}")
    print()
    hr("╭")


def show_settings():
    g = f"{ACC}on{R}" if cfg["greedy"] else f"{FAINT}off{R}"
    print(
        f"  {FAINT}temp{R} {WHITE}{cfg['temp']}{R}   "
        f"{FAINT}top-k{R} {WHITE}{cfg['top_k']}{R}   "
        f"{FAINT}штраф{R} {WHITE}{cfg['penalty']}{R}   "
        f"{FAINT}n{R} {WHITE}{cfg['n']}{R}   "
        f"{FAINT}greedy{R} {g}"
    )


@torch.no_grad()
def stream_answer(prompt, delay=0.018):
    ids = tok.encode(prompt)
    start = len(ids)
    shown = 0
    injector = CalcInjector()
    for _ in range(cfg["n"]):
        logits = model(torch.tensor([ids[-model.seq_len:]]))[0, -1].clone()
        if cfg["greedy"]:
            nxt = int(logits.argmax())
        else:
            for t, c in Counter(ids[-64:]).items():
                logits[t] -= cfg["penalty"] * c
            logits = logits / max(cfg["temp"], 0.01)
            vals, _ = torch.topk(logits, min(cfg["top_k"], logits.numel()))
            logits[logits < vals[-1]] = -float("inf")
            nxt = int(torch.multinomial(torch.softmax(logits, dim=-1), 1))
        ids.append(nxt)

        raw = tok.decode(ids[start:])
        extra = injector.feed(raw)
        if extra:
            ids.extend(tok.encode(extra))
            continue

        if tok.itos.get(nxt, "") == "\n":
            break

        text = render(raw)
        if len(text) > shown:
            new = text[shown:]
            sys.stdout.write(f"{WHITE}{new}{R}")
            sys.stdout.flush()
            shown = len(text)
            time.sleep(delay)

    final = render(tok.decode(ids[start:])).strip()
    if len(final) > shown:
        sys.stdout.write(f"{WHITE}{final[shown:]}{R}")
    print()


banner()
show_settings()
print(f"{LINE}╰{'─' * (W - 1)}{R}")
print(f"  {FAINT}/help — команды, /quit — выход{R}")
print()

while True:
    try:
        q = input(f"  {ACC}▸{R} {B}ты{R}  ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        break
    if not q:
        continue

    if q.startswith("/"):
        cmd, *rest = q.split()
        if cmd in ("/quit", "/q", "/exit"):
            break
        elif cmd == "/help":
            print(HELP)
        elif cmd == "/params":
            show_settings()
        elif cmd == "/clear":
            banner()
        elif cmd == "/greedy":
            cfg["greedy"] = not cfg["greedy"]
            show_settings()
        elif cmd == "/reset":
            cfg.update(DEFAULTS)
            show_settings()
        elif cmd == "/set" and len(rest) == 2:
            key, val = rest
            try:
                if key == "greedy":
                    cfg["greedy"] = val.lower() in ("1", "on", "true", "да")
                elif key in ("top_k", "n"):
                    cfg[key] = int(val)
                elif key in ("temp", "penalty"):
                    cfg[key] = round(float(val), 2)
                else:
                    print(f"  {FAINT}неизвестный параметр: {key}{R}")
            except ValueError:
                print(f"  {FAINT}не число: {val}{R}")
            show_settings()
        else:
            print(HELP)
        print()
        continue

    full = q if "<вопрос>" in q else f"<вопрос>{q}\n<ответ>"
    sys.stdout.write(f"  {ACC}◐{R} {B}ИИ{R}   ")
    sys.stdout.flush()
    try:
        stream_answer(full)
    except KeyboardInterrupt:
        print(f"\n  {FAINT}прервано{R}")
    print(f"{LINE}{'·' * W}{R}")
    print()

hr("╰")
print(f"  {FAINT}выход. github: {ACC2}github.com/kondrdevv{R}")
print()
