<div align="center">

<img src="logo.png" width="88" alt="Low-LLM">

# Low-LLM

**A language model written from scratch.**
No pretrained weights, no API, no internet — just PyTorch and curiosity.

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-8A7C72?style=flat-square)](LICENSE)
[![Params](https://img.shields.io/badge/params-30M-C44AE6?style=flat-square)](#model)
[![Telegram](https://img.shields.io/badge/telegram-%40lowllm-26A5E4?style=flat-square&logo=telegram&logoColor=white)](https://t.me/lowllm)

[Releases](../../releases) · [Benchmark](#benchmark) · [Telegram](https://t.me/lowllm)

</div>

---

## What this is

A tiny transformer that learns Russian text from the ground up: its own BPE tokenizer,
its own architecture, its own training loop. Everything fits in a few hundred lines and
runs on a laptop.

It is deliberately **small and dumb**. It gets surprisingly good at a handful of narrow
tasks, then fails in funny ways on everything else. The point is to watch exactly where
that line is — and then move it.

| It is | It is not |
|---|---|
| A sandbox for understanding how transformers learn | An assistant you can rely on |
| Fully offline, one file of weights | A product or a service |
| Honest about its failures | A ChatGPT competitor |

---

## Model

| | |
|---|---|
| Parameters | **98M** — 12 layers × 768, 12 heads (GPT-2 small shape) |
| Context | 512 tokens |
| Tokenizer | BPE, vocab 8192, word-boundary markers |
| Corpus | ~1 GB characters: Wikipedia + Wikisource + FineWeb-2 + generated Q&A (20%) |
| Training | 4-6 hours on a free Colab T4 |

---

## Benchmark

179 hand-written questions, `temperature = 0.0`. An answer is either right or wrong —
no partial credit, no re-rolling until it looks good.

| Category | 0.0.5 | 0.0.6 |
|---|---:|---:|
| Capitals | 48 / 48 · 100% | **48 / 48 · 100%** |
| Word categories | 36 / 36 · 100% | **36 / 36 · 100%** |
| Refusals to nonsense | 4 / 7 · 57% | **4 / 7 · 57%** |
| Two-digit addition | 10 / 40 · 25% | **40 / 40 · 100%** |
| Letter counting | 4 / 18 · 22% | **12 / 18 · 67%** |
| Three-digit addition | 4 / 30 · 13% | **30 / 30 · 100%** |
| **Total** | **106 / 179 · 59%** | **170 / 179 · 95%** |

The jump is real, but it has an asterisk: **the benchmark is not held out.** Addition and
capitals in the test use the same templates and number ranges as the training Q&A, so a
large part of this score is pattern recognition, not arithmetic. Ask the model something
outside those templates and it still falls apart.

<details>
<summary>What the numbers actually mean</summary>

<br>

**Addition is now memorised, not computed.** 100% on sums the model has seen in training
does not mean it can add — it means it recognises the shape of the task and reproduces
the step-by-step answer.

**Letter counting improved from 4/18 to 12/18, and now the errors are off by one.**
`мост` → 5 instead of 4, `лампа` → 4 instead of 5. It counts, just inaccurately.

**Refusals are still 4/7.** `ASDFGHJKL` → `Вашингтон`, a random digit string produces a
column addition, and `Кто такая капуста?` still returns `Не знаю такого. Я знаю только овощ.`

</details>

---

## Versions

| | 0.0.1 | 0.0.2 | 0.0.3 | 0.0.4 | 0.0.5 | 0.0.6 |
|---|---|---|---|---|---|---|
| Parameters | 0.5M | 1.9M | 1.9M | 17M | 30M | **98M** |
| Shape | 2 × 128 | 4 × 192 | 4 × 192 | 6 × 384 | 8 × 480 | **12 × 768** |
| Data | Q&A only | Q&A only | Q&A only | 120M Wikipedia | 236M | **~1 GB, Q&A 20%** |
| Tokenizer | bytes | bytes | bytes | BPE 8192 | BPE 8192 | BPE 8192 |
| Context | 160 | 224 | 224 | 384 | 512 | **512** |
| Steps | 2 000 | 2 500 | 3 000 | 30 000 | 30 000 | 30 000 |
| Trained on | CPU | CPU | CPU | T4 | T4 | T4 |

### The trade-off

More prose in the corpus made the text flow better and cost part of the arithmetic.
Q&A used to be 35% of the data, now it is 7%:

```
Сложи 12 и 39.  ->  ... Ответ: 400      (0.0.4 gave 551)
```

That is the honest price of teaching a small model to sound like Russian.

---

## Quick start

**`model.pt` and `bpe.json` are not in the repository** — both live in
[Releases](../../releases), because a model only works with the exact vocabulary it was
trained with.

1. Download `model.pt` **and** `bpe.json` from the same release.
2. Put both next to the code.

```powershell
pip install torch
python chat.py
```

If the files live elsewhere:

```powershell
python chat.py "C:\path\to\folder-with-model.pt"
```

Generate without the interactive chat:

```powershell
python generate.py --prompt "Москва — это " --n 120
python generate.py --greedy --prompt "Москва — это "
```

<details>
<summary>Chat commands</summary>

<br>

```
/set temp 0.5        lower the temperature
/set top_k 20        sample from the 20 best tokens
/set penalty 1.0     stronger repetition penalty
/set n 200           answer length
/greedy              switch argmax on/off
/params              show current settings
/reset               back to defaults
/clear               clear the screen
/quit                exit
```

Defaults: `temp=0.7  top_k=40  penalty=0.6  n=120`.

</details>

---

## What it actually says

Sometimes it works:

```
Ты: Какая столица Франции?
ИИ: Париж

Ты: Что такое роза?
ИИ: роза — это цветок.

Ты: Кто такая капуста?
ИИ: Не знаю такого. Я знаю только овощ.

Ты: спасибо
ИИ: Пожалуйста.
```

Sometimes it really does not:

```
Ты: Сложи 12 и 39.
ИИ: Шаг 1: единиц 1+9=10, пишем 0, перенос 1 ... Ответ: 400

Ты: Что такое квантовая физика?
ИИ: Это фрукт.

Ты: ыапщжриогыщпилмрщшвакпро0зкауфыошпщыарвзпщшфрош
ИИ: Привет! Чем помочь?
```

The dialogue format is learned well enough that the model keeps producing
question/answer pairs on its own after it finishes answering. Anything it has never
seen collapses into the most common template.

---

## Train it yourself

Everything runs on a free Colab T4 — see [`COLAB.md`](COLAB.md) for the step-by-step.
Roughly 30–40 minutes of preprocessing and about 76 minutes for 30 000 steps.

Local CPU training works too, just many times slower.

---

## Files

| File | What it does |
|---|---|
| `bpe.py` | BPE tokenizer — train, save, load, encode, decode |
| `model.py` | the transformer — 8 layers × 480, context 512 |
| `make_corpus.py` | builds the corpus: Wikipedia + Wikisource + Q&A |
| `pretrain.py` | training loop — fp16, token cache, checkpoints, cosine LR |
| `generate.py` | sampling: top-k, temperature, repetition penalty, `--greedy` |
| `chat.py` | interactive chat with live settings |
| `COLAB.md` | step-by-step Colab instructions |
| `bpe.json` | vocabulary — **download from Releases** |
| `model.pt` | weights — **download from Releases** |

---

## Community

There is a Telegram channel where the whole thing is built in public — training logs,
failed runs, screenshots of the model saying something stupid, and releases as they
happen.

**[@lowllm](https://t.me/lowllm)** — the community is **Russian-speaking**, and so is
most of the content. If you write in English, that is fine too, just expect slower
answers.

---

## License

MIT — see [LICENSE](LICENSE).

The model does not know what a license is. It is now protected better than it knows
12 + 39.
