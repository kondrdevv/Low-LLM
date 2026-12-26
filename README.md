<div align="center">

<img src="logo.png" width="88" alt="Low-LLM">

# Low-LLM

**A language model written from scratch.**

No pretrained weights, no API, no internet — just PyTorch, a 24.6B-character corpus, and curiosity.

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-8A7C72?style=flat-square)](LICENSE)
[![Params](https://img.shields.io/badge/params-350.8M-C44AE6?style=flat-square)](#model)
[![Telegram](https://img.shields.io/badge/telegram-%40lowllm-26A5E4?style=flat-square&logo=telegram&logoColor=white)](https://t.me/lowllm)

[Releases](../../releases) · [Hugging Face](https://huggingface.co/bykondr/Low-LLM-0.1) · [Telegram](https://t.me/lowllm)

</div>

---

## What is 0.1?

0.1 is the first **scale jump** of Low-LLM: from the 98M-parameter, 185M-token experiment of 0.0.6 to a **350.8M-parameter model trained on 7.0B tokens**, with a Llama-style architecture and a 16k BPE tokenizer.

It is still deliberately small, still written from scratch, and still not a ChatGPT competitor. The point is to build the whole stack ourselves — tokenizer, architecture, data pipeline, training loop, evaluation and GGUF export — and watch how far a small model gets.

## What you need (read this first)

Low-LLM 0.1 is published as the **SFT edition**; the files are not interchangeable:

| What you want to do | Required files | Where to get them |
|---|---|---|
| GGUF chat **with working `<calc>` / `<date>` tools** (supported) | `lowllm-0.1-sft-f16.gguf` + **`gguf_chat.py`** + **`bpe.py`** + **`calc.py`** + **`bpe.json`** (needs `pip install llama-cpp-python`) | GGUF and `bpe.json` from [Hugging Face](https://huggingface.co/bykondr/Low-LLM-0.1); wrapper, `bpe.py` and `calc.py` from this GitHub repo |
| Raw llama.cpp / Ollama | `lowllm-0.1-sft-f16.gguf` only | loads, but llama.cpp's built-in SPM tokenizer does not match our custom BPE — use `gguf_chat.py` for correct tokenization |
| PyTorch chat/generation | `chat.py` or `generate.py` + `model.py` + `bpe.py` + **`calc.py`** + **`model_weights_sft.pt`** + **`bpe.json`** | code in this repo; SFT weights and tokenizer published on Hugging Face; `model.pt` and base-only weights are **not** published |
| Training / export | repo scripts (`pretrain_ddp.py`, `prepare_tokens.py`, `export_gguf.py`, `calc.py`, ...) + checkpoint + `bpe.json` | this repo; checkpoint must be produced locally |

Important:
- Without **`bpe.py`**, `gguf_chat.py`, `chat.py` and `generate.py` fail on `import bpe`; without **`calc.py`**, they fail on `import calc` and `<calc>` / `<date>` tool calls cannot be executed.
- Without **`bpe.json`**, `gguf_chat.py` cannot encode prompts with the exact training BPE, and `chat.py`/`generate.py` also fail. Raw llama.cpp/Ollama use their own SPM tokenizer and produce different token IDs.
- Without `model.py` / `bpe.py` (PyTorch) or `gguf_chat.py`/`bpe.py`/`calc.py`/`bpe.json` (GGUF), tool calls are not executed: a raw llama.cpp run may print `<calc>…</calc>` tags as plain text and give wrong arithmetic.
- The GGUF file itself is weights + tokenizer metadata only; it cannot execute Python code. The tool layer and exact BPE tokenization are provided by **`gguf_chat.py`** + repo code.

## What's new in 0.1

| | 0.0.6 | **0.1** |
|---|---|---|
| Parameters | 98M | **350.8M** |
| Shape | 12 layers × 768 | **26 layers × 1024** |
| Architecture | GPT-2-like: LayerNorm, MHA, GELU | **Llama-style: pre-RMSNorm, RoPE, SwiGLU, GQA (16Q/4KV), tied embeddings, no biases** |
| Context | 512 | **1024** |
| Tokenizer | BPE 8 192 | **BPE 16 384** |
| Training data | ~0.7B characters / ~184M tokens seen | **24.62B characters / 7.04B tokens** |
| Training | 30 000 steps on a Colab T4 | **213 624 steps on 1× AMD Instinct MI300X, bf16** |
| Final loss | ~1.9 | **2.241** |
| Tools | none | **`<calc>` / `<date>` protocol in Q&A data + Python wrappers** |
| Weights | `model.pt` | **SFT GGUF f16 + `model_weights_sft.pt` + `bpe.json` published on Hugging Face (`model.pt` and base-only weights not published)** |

---

## What is published

The **SFT edition** is the only published 0.1 model:

| Artifact | Size | What it is | Run with |
|---|---:|---|---|
| `lowllm-0.1-sft-f16.gguf` | ~702 MiB (~736 MB) | SFT chat model, f16 GGUF + tokenizer metadata | `gguf_chat.py` + `bpe.py` + `calc.py` + `bpe.json` |
| `model_weights_sft.pt` | ~1.4 GB | SFT weights-only PyTorch export (fp32) | `chat.py` or `generate.py` + `model.py` + `bpe.py` + `calc.py` + `bpe.json` |
| `bpe.json` | ~1.0 MB | 16,384-token BPE vocabulary | required by `gguf_chat.py` and the PyTorch path; raw llama.cpp's embedded tokenizer is not exact |

`model.pt` and base-only weights are **not published**: base-only files are not distributed; `model.pt` (~4.2 GB) is the training checkpoint with optimizer state.

### SFT edition

The SFT edition starts from the 0.1 base checkpoint and is trained for one epoch on **1,000,000 synthetic Q&A pairs (40.25M tokens)** with answer-only loss; 50% of arithmetic questions use the `<calc>` tool-call format. Hyperparameters: batch size 32, lr 5e-5, AdamW, bf16, 1 epoch. Result: **30,625** steps, validation loss **0.0195**, time **29 min 55 s (1795 s)**. This is the published chat model.

**Use each artifact only with the software from this repository.** The formats are not interchangeable: `model_weights_sft.pt` works only through the PyTorch scripts here (`chat.py` / `generate.py` with `model.py`, `bpe.py`, `calc.py`), while the GGUF works only through `gguf_chat.py` + `bpe.py` + `calc.py` + `bpe.json` here for correct tokenization and tool calls (raw llama.cpp/Ollama tokenize this custom BPE differently). Do not mix files from other projects or older releases.

## Model

| | |
|---|---|
| Architecture | decoder-only Transformer |
| Parameters | **350 802 944** (~350.8M) |
| Layers | 26 |
| Hidden size | 1024 |
| Heads | 16 query heads × 64, 4 KV heads (GQA 4:1) |
| FFN | SwiGLU, inner size 3328 |
| Normalization | pre-RMSNorm |
| Positions | RoPE (no learned positional embeddings) |
| Embeddings | tied: `tok.weight` is also the output head |
| Biases | none |
| Dropout | 0.0 |
| Context length | 1024 tokens |
| Tokenizer | custom BPE, vocab 16 384, word-boundary markers |
| Precision | bf16 training; fp32 weights in `model_weights_sft.pt`, f16 in GGUF |

The architecture is intentionally close to LLaMA so that weights map cleanly to `llama.cpp` / GGUF (`arch = llama`).

---

## Data

The final training corpus is **24.62B characters (44.07 GB UTF-8)**, tokenized with our 16k BPE into **7.04B tokens**:

| Source | Share of characters | What it is |
|---|---:|---|
| Filtered web — FineWeb-2 RU (`krysyuk/fineweb-2-russian-quality-full`) | ~72% | Russian web text after dedup/filtering |
| Wikipedia RU (`wikimedia/wikipedia`, `20231101.ru`) | ~7% | encyclopedic prose |
| Wikisource RU (`wikimedia/wikisource`, `20231201.ru`) | ~11% | books and literature |
| Synthetic Q&A | ~10% | generated programmatically with `qa_gen.py` / `qa_wiki.py` |

Notes:
- Paragraph filters: 200–4000 characters, no archaic letters, no URLs, ≤12% digits, Cyrillic ≥80% of letters, CRC32 dedup.
- Q&A includes capitals, word categories, letter counting, multi-digit arithmetic, dates, unit conversions and tool-call examples (`<calc>`, `<date>`), interleaved across the corpus.
- The final token array has **7,041,469,702 tokens**: 6.773B from the main corpus plus 268M tokens from an additional FineWeb-2 shard to reach the 7B target.
- Cooldown data (`tokens_hq.npy`, **1.42B tokens**) is Wikipedia + Wikisource + Q&A, used for the last 12% of steps.

---

## Training

| | |
|---|---|
| Hardware | **1× AMD Instinct MI300X (192 GB)** on AMD Developer Cloud |
| Software | ROCm + PyTorch, `torchrun`, bf16 |
| Global batch | 32 × 1024 = **32 768 tokens/step** |
| Steps | **213 624** → 7.00B tokens |
| Optimizer | AdamW, lr 3e-4, betas (0.9, 0.95), weight decay 0.1 on matrices, grad clip 1.0 |
| Schedule | WSD: warmup → stable 3e-4 → linear decay to 0 |
| Cooldown | last 12% of steps on `tokens_hq.npy` |
| Speed | ~80.6k tokens/s |
| VRAM | ~62.7 GB |
| Wall time | **1448 min (24 h 8 min)** |
| Final loss | **2.241** |

Training uses random windows from the token array: 7.0B tokens seen is ~99.4% of the 7.04B-token dataset by volume, but it is random sampling with replacement, not a strict sequential pass.

---

## Quick start (GGUF — via `gguf_chat.py`)

- **`lowllm-0.1-sft-f16.gguf`** — SFT chat model, ~702 MiB (~736 MB), `arch = llama`.
- Quantized builds (`Q8_0`, `Q4_K_M`) if published.

Download `lowllm-0.1-sft-f16.gguf` and `bpe.json` from Hugging Face: **https://huggingface.co/bykondr/Low-LLM-0.1** into one folder together with `gguf_chat.py`, `bpe.py` and `calc.py` from this repo. Then run (no arguments needed):

```powershell
pip install llama-cpp-python
python gguf_chat.py
```

`gguf_chat.py` encodes prompts as token IDs with the repo's exact BPE (`bpe.py` + `bpe.json`) and executes closed `<calc>` / `<date>` tags. Raw `llama-cli` / Ollama use llama.cpp's built-in tokenizer, which does not reproduce our custom BPE exactly and does not execute tool tags — don't use them for supported output.

## Quick start (PyTorch — `model_weights_sft.pt`)

Use the published **`model_weights_sft.pt`** and **`bpe.json`** with `chat.py` or `generate.py` from this repository — place them in one folder (with `chat.py`/`generate.py`, `model.py`, `bpe.py`, `calc.py`) and run with `torch`:

```powershell
pip install torch
python chat.py "C:\path\to\lowllm-0.1"
```

Non-interactive generation:

```powershell
python generate.py --ckpt "C:\path\to\lowllm-0.1" --prompt "Москва — это " --n 120
python generate.py --ckpt "C:\path\to\lowllm-0.1" --greedy --prompt "Москва — это "
```

Model files:
- **`model_weights_sft.pt`** — published SFT weights-only PyTorch export (~1.4 GB, fp32); auto-picked by `chat.py` / `generate.py`.
- **`bpe.json`** — published 16k BPE vocabulary (~1 MB); required by `gguf_chat.py` and the PyTorch path.
- **`lowllm-0.1-sft-f16.gguf`** — published SFT GGUF (~702 MiB); for `gguf_chat.py` + `bpe.py` + `calc.py` + `bpe.json`.
- **`model.pt`** — **not published** (~4.2 GB); full training checkpoint with optimizer state, only needed for training/resume.

You can export a GGUF yourself from `model_weights_sft.pt` (or a local `model.pt`): `python export_gguf.py --model <dir> --out lowllm-0.1-sft-f16.gguf` (needs `pip install gguf`).

---

## GGUF / llama.cpp

- `lowllm-0.1-sft-f16.gguf` — SFT f16 weights, ~702 MiB, `arch = llama`.
- Quantized builds (`Q8_0`, `Q4_K_M`) can be produced with `llama-quantize` when available.

Use the supported wrapper from this repo (it requires `bpe.py`, `calc.py` and `bpe.json` in the same folder or next to `gguf_chat.py`):

```powershell
python gguf_chat.py
```

Caveats:
- The model uses a custom BPE with `▁` markers and its own pre-tokenizer. GGUF metadata contains an SPM-style tokenizer for compatibility, but llama.cpp's built-in tokenizer does **not** reproduce our BPE; raw `llama-cli` / Ollama produce different token IDs and unreliable output. `gguf_chat.py` bypasses it by encoding prompts with `bpe.py` + `bpe.json` into token IDs.
- `<calc>` / `<date>` tool calls are **not executed** by llama.cpp; `gguf_chat.py` + `calc.py` executes them. The PyTorch path uses `chat.py`/`generate.py` + `calc.py` + `model_weights_sft.pt` + `bpe.json`.

---

## Files

| File | What it does |
|---|---|
| `model.py` | `LowLLM` + preset `0.1` (26×1024, GQA 16Q/4KV, RoPE, RMSNorm, SwiGLU, tied embeddings) |
| `bpe.py` | BPE 16k tokenizer: train, save/load, encode/decode |
| `fetch_fast.py`, `build_corpus_stream.py` | download/filter raw sources and build streaming corpus |
| `make_corpus_big.py`, `qa_gen.py`, `qa_wiki.py` | corpus builder and synthetic Q&A generator |
| `prepare_tokens.py` | encode corpus into `tokens.npy` / `tokens_hq.npy` (uint16) |
| `pretrain_ddp.py` | DDP training, bf16, checkpointing, WSD schedule, HQ cooldown |
| `run_amd.py` | AMD launcher: env check → smoke → full training → export |
| `export_gguf.py` | export modern Low-LLM checkpoint to GGUF (`arch = llama`) |
| `calc.py` | safe AST calculator, date tools, `<calc>/<date>` injector |
| `gguf_chat.py` | GGUF chat via `llama-cpp-python` with working `<calc>` / `<date>` tool injection |
| `chat.py`, `generate.py` | interactive chat and non-interactive generation |
| `telegram_bot.py`, `BOT.md` | Telegram bot for Low-LLM 0.1 SFT: Q&A, group chat, tools (`<calc>` / `<date>`), commands and setup guide |
| `AMD.md`, `CONCEPT.md` | AMD runbook and 0.1 design document |

---

## What it can and can't do

**Expected strengths**
- More coherent text and longer context than 0.0.6 thanks to 350M parameters, 7B tokens and context 1024.
- Better Russian-language facts, encyclopedic and book-style prose.
- Template-based math/date tasks when the `<calc>` / `<date>` tools are executed by the Python wrappers.
- Reproducible from scratch on a single AMD GPU — no pretrained weights.

**Limitations**
- 0.1 SFT is tuned on synthetic Q&A and is much better at short answers/tools, but it is still a small 350M model, not a general assistant.
- 350M parameters is small; expect confident nonsense outside the training distribution.
- Exact arithmetic and calendar logic live in the tool protocol, not in the weights.
- Primarily a Russian-language model; English and other languages are weak.
- Raw llama.cpp/Ollama tokenization does not match our custom BPE; use `gguf_chat.py` + `bpe.json`.

---

## License

MIT — see [LICENSE](LICENSE). Model weights are released under MIT; original dataset sources remain subject to their own licenses.

## Community

Built in public: training logs, failed runs and release notes are posted in **[@lowllm](https://t.me/lowllm)**. GitHub: [kondrdevv/Low-LLM](https://github.com/kondrdevv/Low-LLM).
