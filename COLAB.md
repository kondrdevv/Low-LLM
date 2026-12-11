# Low-LLM 0.0.6 — обучение на Google Colab (T4)

Модель **98M параметров** (12 слоёв × 768, 12 голов) — архитектурно это тот же
рецепт, что у GPT-2 small (12 × 768), только словарь меньше и контекст короче.
Корпус: ~0.7 ГБ символов — Википедия, Викитека, отфильтрованный веб (FineWeb-2 RU) и Q&A с долей **20%**.

Всё сохраняется на Google Drive, обучение можно прерывать и продолжать.

## Что важно понимать заранее

GPT-2 small — это 124M параметров **и 40 ГБ текста (~10 млрд токенов)**.
Твоя 0.0.6 будет той же формы, но данных в ней в десятки раз меньше.
Поэтому качество будет «между 0.0.5 и GPT-2», а не GPT-2.

Если хочется ближе к GPT-2 — нужно не увеличивать модель, а **добавлять данные**:
каждый миллиард токенов на T4 — это примерно двое суток.

## Шаги

### 1. Новый блокнот, GPU
`Среда выполнения` → `Сменить тип среды` → **T4 GPU** → Сохранить.

### 2. Drive (для чекпойнтов)
```python
from google.colab import drive
drive.mount("/content/drive")
```

### 3. Загрузить код
Загрузи архив проекта в Files и распакуй:
```python
!unzip -o Low-LLM.zip -d .
```

### 4. Википедия (~300M символов, 20–30 мин)
```python
!pip install -q datasets
from pathlib import Path
Path("data").mkdir(exist_ok=True)
from datasets import load_dataset

ds = load_dataset("wikimedia/wikipedia", "20231101.ru", split="train", streaming=True)
buf, n = [], 0
for row in ds:
    buf.append(row["text"]); n += len(row["text"])
    if n > 300_000_000:
        break
Path("data/wiki.txt").write_text("\n\n".join(buf), encoding="utf-8")
print("wiki:", n / 1e6, "M chars")
```

### 5. Книги Wikisource (~200M символов, 20–30 мин)
```python
ds = load_dataset("wikimedia/wikisource", "20231201.ru", split="train", streaming=True)
buf, n = [], 0
for row in ds:
    t = row["text"]
    if len(t) < 300:
        continue
    buf.append(t); n += len(t)
    if n > 200_000_000:
        break
Path("data/books.txt").write_text("\n\n".join(buf), encoding="utf-8")
print("books:", n / 1e6, "M chars")
```

### 6. Собрать корпус с Q&A 25%
```python
!python make_corpus.py --wiki data/wiki.txt --books data/books.txt \
    --out data/corpus.txt --chat 1400000 --qa-share 0.25
```
Должно вывести ~280M символов и **доля Q&A: 25%**.
Если хочешь больше текста — увеличь `--chat` пропорционально (Q&A ≈ 50 символов на пару).

### 7. Обучение (4–6 часов на T4)
```python
!python pretrain.py --data data/corpus.txt --steps 30000 \
    --preset 0.0.6 --seq 512 --batch 6 --grad-accum 2 \
    --out /content/drive/MyDrive/low-llm-06
```

Что происходит:
- BPE обучается один раз и сохраняется в `bpe.json`;
- корпус кодируется в `tokens_512.npy` — первый раз 40–70 минут (в 2 процесса);
- чекпойнт каждые 250 шагов, **вместе с состоянием оптимизатора**;
- при обрыве та же команда продолжит с последнего шага.

Если хочется контекст как у GPT-2:
```python
!python pretrain.py --data data/corpus.txt --steps 30000 \
    --preset 0.0.6 --seq 1024 --batch 3 --grad-accum 4 \
    --out /content/drive/MyDrive/low-llm-06-1024
```
Это заметно медленнее и требует отдельного кэша токенов (`tokens_1024.npy`).

### 8. Проверка качества
```python
import torch
from bpe import BPE
from model import LowLLM, PRESETS

D = "/content/drive/MyDrive/low-llm-06"
tok = BPE.load(f"{D}/bpe.json")
ck = torch.load(f"{D}/model.pt", map_location="cpu")
m = LowLLM(len(tok.vocab), seq_len=512, **PRESETS["0.0.6"]).eval()
m.load_state_dict(ck["state_dict"])

@torch.no_grad()
def gen(prompt, n=90):
    ids = tok.encode(prompt)
    for _ in range(n):
        lg = m(torch.tensor([ids[-512:]]))[0, -1]
        ids.append(int(lg.argmax()))
    return tok.decode(ids)

print(gen("<вопрос>Какая столица Франции?\n<ответ>"))
print(gen("<вопрос>Сложи 12 и 39.\n<ответ>"))
```

### 9. Бенчмарк
```python
!python bench.py --model /content/drive/MyDrive/low-llm-06 \
    --out /content/drive/MyDrive/low-llm-06/bench.json
```

## Ожидания

| Что | Было в 0.0.5 | Ожидание в 0.0.6 |
|---|---|---|
| Параметры | 30M | 98M |
| Связность | фраза-две | абзац без развала |
| Арифметика | 25% на 2-значных | 50–65% (вернули Q&A и перенос) |
| Отказы | 57% | 70–85% |

## Если что-то не так

| Симптом | Причина |
|---|---|
| `CUDA out of memory` | `--batch 4`, потом `--batch 3`, либо `--seq 384` |
| Долго висит на `tokens:` | первый раз кодирует корпус, 40–70 мин, потом кэш |
| `parallel encode failed` | нет `fork` (Windows) — просто медленнее, не ошибка |
| Обрыв сессии | запусти шаг 7 заново: `resumed from step N (with optimizer)` |
| Хочу больше данных | увеличь шаги 4–5, затем `--chat` в шаге 6 пропорционально |
