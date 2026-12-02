# Low-LLM 0.0.5 — обучение на Google Colab (T4)

Модель ~30M параметров (8 слоёв × 480, контекст 512), BPE на 8192 токена,
корпус: Википедия + книги Wikisource + Q&A + школьные примеры.
Всё сохраняется на Google Drive, обучение можно прерывать и продолжать.

## Шаги

### 1. Новый блокнот, GPU
`Среда выполнения` → `Сменить тип среды` → **T4 GPU** → Сохранить.

### 2. Drive (для чекпойнтов)
```python
from google.colab import drive
drive.mount("/content/drive")
```

### 3. Загрузить код
Загрузи `Low-LLM-004.zip` в Files и распакуй:
```python
!unzip -o Low-LLM-004.zip -d .
```

### 4. Википедия (~120M символов, 10–15 мин)
```python
!pip install -q datasets
from pathlib import Path
Path("data").mkdir(exist_ok=True)
from datasets import load_dataset

ds = load_dataset("wikimedia/wikipedia", "20231101.ru", split="train", streaming=True)
buf, n = [], 0
for row in ds:
    buf.append(row["text"]); n += len(row["text"])
    if n > 120_000_000:
        break
Path("data/wiki.txt").write_text("\n\n".join(buf), encoding="utf-8")
print("wiki:", n / 1e6, "M chars")
```

### 5. Книги Wikisource (~80–100M символов, 10–15 мин)
```python
ds = load_dataset("wikimedia/wikisource", "20231201.ru", split="train", streaming=True)
buf, n = [], 0
for row in ds:
    t = row["text"]
    if len(t) < 300:
        continue
    buf.append(t); n += len(t)
    if n > 100_000_000:
        break
Path("data/books.txt").write_text("\n\n".join(buf), encoding="utf-8")
print("books:", n / 1e6, "M chars")
```

### 6. Собрать корпус
```python
!python make_corpus.py --wiki data/wiki.txt --books data/books.txt \
    --out data/corpus.txt --chat 120000
```
Должно вывести 200–250M символов и долю Q&A около 3–4%.

### 7. Обучение (4–5 часов на T4)
```python
!python pretrain.py --data data/corpus.txt --steps 30000 \
    --out /content/drive/MyDrive/low-llm-05
```
- BPE и токенизированный корпус кэшируются на Drive (`bpe.json`, `tokens_512.npy`) — повторный запуск не пересобирает их;
- чекпойнт каждые 250 шагов;
- при обрыве — та же команда, продолжит с последнего шага.

### 8. Проверка
```python
import torch
from bpe import BPE
from model import LowLLM

D = "/content/drive/MyDrive/low-llm-05"
tok = BPE.load(f"{D}/bpe.json")
ck = torch.load(f"{D}/model.pt", map_location="cpu")
m = LowLLM(len(tok.vocab)).eval()
m.load_state_dict(ck["state_dict"])

@torch.no_grad()
def gen(prompt, n=80):
    ids = tok.encode(prompt)
    for _ in range(n):
        lg = m(torch.tensor([ids[-512:]]))[0, -1]
        ids.append(int(lg.argmax()))
    return tok.decode(ids)

print(gen("<вопрос>Какая столица Франции?\n<ответ>"))
print(gen("<вопрос>Сложи 12 и 39.\n<ответ>"))
```

## Ожидания

- **Связность** должна заметно вырасти по сравнению с 0.0.4 за счёт книг.
- **Арифметика** может просесть: доля Q&A в корпусе упала до 3–4%, а текста стало вдвое больше.
- Если хочется сохранить навыки сильнее — подними `--chat` до 300000 (доля Q&A ~8%).

## Если что-то не так

| Симптом | Причина |
|---|---|
| `CUDA out of memory` | уменьши `--batch` до 4 или `--seq` до 384 |
| Долго висит на `tokens:` | первый раз кодирует корпус в Python, 20–40 мин, потом кэш |
| Всё ещё на `corpus:` | учится BPE на 2M символов, 5–10 мин |
| Обрыв сессии | запусти шаг 7 заново, `resumed from step N` |
