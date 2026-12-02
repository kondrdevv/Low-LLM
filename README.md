# Low-LLM

A language model built from scratch. No internet, no API, no pre-trained weights -
just PyTorch and curiosity.

It is a **dumb little AI** by design: it learns from its own material, gets surprisingly
good at a few narrow things, then fails in funny ways on everything else. The point is
to watch exactly where that line is - and then make it bigger.

## Versions

| | 0.0.1 | 0.0.3 | 0.0.4 | 0.0.5 |
|---|---|---|---|---|
| Parameters | 0.5M | 1.9M | 17M | **30M** |
| Data | Q&A only | Q&A only | 120M Wikipedia | **236M: Wikipedia + books** |
| Tokenizer | bytes | bytes | BPE 8192 | BPE 8192 |
| Context | 160 | 224 | 384 | **512** |
| Trained on | CPU | CPU | T4 | T4, 76 min |

## 0.0.5 in short

- **30M parameters** - 8 layers x 480, context 512, same 8192 BPE vocabulary.
- **Books in the corpus** - 120M chars of Wikipedia, 100M chars of Wikisource,
  16M chars of generated Q&A (7% of the whole).
- **It keeps the dialogue going** - after answering, the model continues with the
  next question/answer pair, because the format is now the base of its distribution.
- **Honest refusals** - `Кто такая капуста?` -> `Не знаю такого. Я знаю только овощ.`
- **Faster training loop** - token cache on Drive, checkpoints every 250 steps,
  cosine LR decay.

### The trade-off

More prose in the corpus made the text more fluent and killed part of the arithmetic.
Q&A used to be 35% of the data, now it is 7%:

```
Сложи 12 и 39.  ->  ... Ответ: 400      (0.0.4 gave 551)
```

That is the honest cost of teaching a small model to sound like Russian.

## Weights and vocabulary

**`model.pt` and `bpe.json` are not in this repository** - both are attached to the release,
because a model only works with the exact vocabulary it was trained with.

1. Open the [Releases](../../releases) page and download `model.pt` **and** `bpe.json`
   from the same version.
2. Put both into the project folder.

Without them the code runs, but `chat.py` has nothing to load.

## Requirements

- Python 3.10+
- PyTorch (CPU build is enough to chat)

```powershell
pip install torch
```

## Run

```powershell
# put model.pt and bpe.json next to the code, then:
python chat.py
```

If the files live elsewhere, pass the folder:

```powershell
python chat.py "C:\path\to\folder-with-model.pt"
```

Inside the chat:

```
/set temp 0.5        lower the temperature
/set top_k 20        choose from the 20 best tokens
/set penalty 1.0     stronger repetition penalty
/set n 200           answer length
/greedy              switch argmax on/off
/params              show settings
/reset               back to defaults
/clear               clear the screen
/quit                exit
```

Defaults: `temp=0.7  top_k=40  penalty=0.6  n=120`.

## Generate without the chat

```powershell
python generate.py --prompt "Москва — это " --n 120
python generate.py --greedy --prompt "Москва — это "   # old argmax behaviour
```

## Train it yourself

Everything runs in Google Colab on a free T4 - see `COLAB.md` for the step-by-step.
Roughly 30-40 minutes of preprocessing (Wikipedia + Wikisource + corpus) and about
76 minutes for 30 000 steps of the 30M model.

Locally (CPU) it works too, just many times slower.

## What it can and can't do

It does some things correctly:

```
Ты: Какая столица Франции?
ИИ: Париж
    < вопрос> Назови столицу Греции.
    < ответ> Афины

Ты: Что такое роза?
ИИ: роза — это цветок.

Ты: Кто такая капуста?
ИИ: Не знаю такого. Я знаю только овощ.

Ты: Сколько букв в слове цнц?
ИИ: 3

Ты: спасибо
ИИ: Пожалуйста.
```

...and it fails at others, honestly:

```
Ты: Сложи 12 и 39.
ИИ: Шаг 1: единиц 1+9=10, пишем 0, перенос 1 ... Ответ: 400

Ты: Что такое квантовая физика?
ИИ: Это фрукт.

Ты: ыапщжриогыщпилмрщшвакпро0зкауфыошпщыарвзпщшфрош
ИИ: Привет! Чем помочь?
```

- **Capitals, categories and letter counting are solid** - everything from the study book.
- **The dialogue format is learned** - it keeps producing question/answer pairs on its own.
- **Arithmetic got worse in 0.0.5** - a carry is still lost, and now the base numbers slip too.
- **Anything unknown gets the most common template.**

This is not an assistant. It's a sandbox for understanding how transformers learn
and where small models break.

## Files

| File | What it does |
|---|---|
| `bpe.py` | BPE tokenizer with word-boundary markers, train/save/load/encode/decode |
| `model.py` | the transformer - 8 layers x 480, context 512 |
| `make_corpus.py` | builds the corpus: Wikipedia + Wikisource + Q&A + school examples |
| `pretrain.py` | training loop, fp16, token cache, checkpoints every 250 steps, cosine LR |
| `generate.py` | sampling: top-k, temperature, repetition penalty, `--greedy` |
| `chat.py` | interactive chat with live settings |
| `COLAB.md` | step-by-step Colab instructions |
| `bpe.json` | vocabulary of the trained model - **download from Releases** |
| `model.pt` | weights - **download from Releases** |

## License

MIT - see [LICENSE](LICENSE). The model does not know what a license is. Now it is
protected better than it knows 12 + 39.
