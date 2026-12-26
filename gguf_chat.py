import argparse
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from bpe import BPE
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

CLOSE_TAG_RE = re.compile(r"<\s*/\s*(?:calc|date)\s*>")
DEFAULT_MODEL = HERE / "lowllm-0.1-f16.gguf"
SFT_MODEL = HERE / "lowllm-0.1-sft-f16.gguf"
DEFAULTS = {"temp": 0.7, "top_k": 40, "penalty": 0.6, "n": 120, "greedy": False}
W = 62

HELP = f"""{GREY}команды{R}
  {ACC}/set{R} <параметр> <значение>   {FAINT}temp, top_k, penalty, n{R}
  {ACC}/greedy{R}                      {FAINT}включить/выключить argmax{R}
  {ACC}/params{R}                      {FAINT}показать настройки{R}
  {ACC}/reset{R}                       {FAINT}вернуть значения по умолчанию{R}
  {ACC}/clear{R}                       {FAINT}очистить экран{R}
  {ACC}/help{R}                        {FAINT}эта справка{R}
  {ACC}/quit{R}                        {FAINT}выход{R}"""


def hr(ch="─"):
    print(f"{LINE}{ch}{'─' * (W - 1)}{R}")


def banner(model_path):
    os.system("cls")
    print()
    print(f"  {ACC}{B}◐  Low-LLM{R}  {FAINT}v0.1{R}")
    print(f"  {FAINT}{model_path.name} · GGUF · offline{R}")
    print(f"  {FAINT}разработано Kondr · {ACC2}github.com/kondrdevv{R}")
    print()
    hr("╭")


def show_settings(cfg):
    g = f"{ACC}on{R}" if cfg["greedy"] else f"{FAINT}off{R}"
    print(
        f"  {FAINT}temp{R} {WHITE}{cfg['temp']}{R}   "
        f"{FAINT}top-k{R} {WHITE}{cfg['top_k']}{R}   "
        f"{FAINT}штраф{R} {WHITE}{cfg['penalty']}{R}   "
        f"{FAINT}n{R} {WHITE}{cfg['n']}{R}   "
        f"{FAINT}greedy{R} {g}"
    )


def count_tokens(tok, text):
    try:
        return len(tok.encode(text))
    except Exception:
        return max(1, len(text) // 4)


def generate_with_tools(llm, tok, prompt, max_new=120, temperature=0.7,
                        top_k=40, top_p=0.95, penalty=0.6,
                        greedy=False, max_tool_calls=6, on_text=None):
    answer = ""
    remaining = max_new
    injector = CalcInjector()
    temp = 0.0 if greedy else temperature
    freq_penalty = 0.0 if greedy else max(0.0, penalty)

    def emit():
        if on_text is not None:
            on_text(render(answer))

    for _ in range(max_tool_calls + 1):
        generated = False
        injected = False
        prompt_ids = tok.encode(prompt + answer)
        stream = llm.create_completion(
            prompt_ids,
            max_tokens=max(1, remaining),
            temperature=temp,
            top_k=top_k,
            top_p=top_p,
            repeat_penalty=1.0,
            frequency_penalty=freq_penalty,
            presence_penalty=0.0,
            stop=["\n", "\n<вопрос>"],
            stream=True,
        )
        for chunk in stream:
            piece = ""
            try:
                piece = chunk["choices"][0].get("text") or ""
            except Exception:
                piece = ""
            if not piece:
                continue
            newline_hit = "\n" in piece
            if newline_hit:
                answer += piece.split("\n", 1)[0]
            else:
                answer += piece
            extra = injector.feed(answer)
            if extra is not None:
                matches = list(CLOSE_TAG_RE.finditer(answer))
                if matches:
                    answer = answer[:matches[-1].end()] + extra
                else:
                    answer += extra
                emit()
                injected = True
                break
            generated = True
            emit()
            if newline_hit:
                break

        remaining = max(1, max_new - count_tokens(tok, answer))
        if injected:
            if remaining <= 1:
                break
            continue
        if generated or not injected:
            break
    return answer


def stream_answer(llm, tok, question, cfg, top_p):
    prompt = question if "<вопрос>" in question else f"<вопрос>{question}\n<ответ>"
    shown = 0

    def on_text(text):
        nonlocal shown
        if len(text) > shown:
            sys.stdout.write(f"{WHITE}{text[shown:]}{R}")
            sys.stdout.flush()
            shown = len(text)

    raw = generate_with_tools(
        llm,
        tok,
        prompt,
        max_new=cfg["n"],
        temperature=cfg["temp"],
        top_k=cfg["top_k"],
        top_p=top_p,
        penalty=cfg["penalty"],
        greedy=cfg["greedy"],
        on_text=on_text,
    )
    final = render(raw).strip()
    if len(final) > shown:
        sys.stdout.write(f"{WHITE}{final[shown:]}{R}")
    print()


def main():
    ap = argparse.ArgumentParser(description="Low-LLM 0.1 GGUF chat with working <calc>/<date> tools")
    default_model = SFT_MODEL if SFT_MODEL.exists() else DEFAULT_MODEL
    ap.add_argument("--model", default=str(default_model),
                    help="path to GGUF model (default: lowllm-0.1-sft-f16.gguf if present, else lowllm-0.1-f16.gguf)")
    ap.add_argument("--once", default="", help="single question, non-interactive")
    ap.add_argument("--n", type=int, default=DEFAULTS["n"])
    ap.add_argument("--temp", type=float, default=DEFAULTS["temp"])
    ap.add_argument("--top-k", type=int, default=DEFAULTS["top_k"])
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--penalty", type=float, default=DEFAULTS["penalty"])
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--n-ctx", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    model_path = Path(args.model).expanduser().resolve()
    if not model_path.exists():
        raise SystemExit(f"нет файла модели: {model_path}")

    bpe_path = model_path.parent / "bpe.json"
    if not bpe_path.exists():
        bpe_path = HERE / "bpe.json"
    if not bpe_path.exists():
        raise SystemExit(f"нет bpe.json рядом с моделью ({model_path.parent}) или gguf_chat.py")

    try:
        from llama_cpp import Llama
    except ImportError:
        raise SystemExit("Нужен llama-cpp-python: pip install llama-cpp-python")

    tok = BPE.load(bpe_path)
    llm_kwargs = {"model_path": str(model_path), "n_ctx": args.n_ctx, "verbose": False}
    if args.threads:
        llm_kwargs["n_threads"] = args.threads
    llm = Llama(**llm_kwargs)

    cfg = {
        "temp": args.temp,
        "top_k": args.top_k,
        "penalty": args.penalty,
        "n": args.n,
        "greedy": args.greedy,
    }

    def ask(question):
        prompt = question if "<вопрос>" in question else f"<вопрос>{question}\n<ответ>"
        raw = generate_with_tools(
            llm,
            tok,
            prompt,
            max_new=cfg["n"],
            temperature=cfg["temp"],
            top_k=cfg["top_k"],
            top_p=args.top_p,
            penalty=cfg["penalty"],
            greedy=cfg["greedy"],
        )
        return render(raw).strip()

    if args.once:
        print(ask(args.once))
        return

    banner(model_path)
    show_settings(cfg)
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
                show_settings(cfg)
            elif cmd == "/clear":
                banner(model_path)
            elif cmd == "/greedy":
                cfg["greedy"] = not cfg["greedy"]
                show_settings(cfg)
            elif cmd == "/reset":
                cfg.update(DEFAULTS)
                show_settings(cfg)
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
                show_settings(cfg)
            else:
                print(HELP)
            print()
            continue

        sys.stdout.write(f"  {ACC}◐{R} {B}ИИ{R}   ")
        sys.stdout.flush()
        try:
            stream_answer(llm, tok, q, cfg, args.top_p)
        except KeyboardInterrupt:
            print(f"\n  {FAINT}прервано{R}")
        print(f"{LINE}{'·' * W}{R}")
        print()

    hr("╰")
    print(f"  {FAINT}выход. github: {ACC2}github.com/kondrdevv{R}")
    print()


if __name__ == "__main__":
    main()
