# Low-LLM 0.1 на AMD GPU (8×MI300X)

Грант: $100 ≈ 6,25 машинных часа × 8×MI300X (~$16/час).

Ключевое правило: **всё, что не требует GPU, делаем локально**, на арендованную
машину привозим готовые `tokens.npy` и `bpe.json`. На сервере — только
проверка окружения, короткий smoke, пилот и полный прогон.

---

## 1. Локально (до аренды GPU)

### 1.1 Корпус (~45 ГБ текста)

```bash
python - <<'EOF'
from pathlib import Path
from datasets import load_dataset
Path("data").mkdir(exist_ok=True)

def grab(repo, cfg, out, cap_bytes, min_len=0):
    ds = load_dataset(repo, cfg, split="train", streaming=True)
    n = 0
    with open(out, "w", encoding="utf-8") as f:
        for row in ds:
            t = row.get("text") or ""
            if min_len and len(t) < min_len:
                continue
            f.write(t + "\n\n"); n += len(t) + 2
            if n >= cap_bytes:
                break
    print(out, n / 1e9, "GB")

grab("wikimedia/wikipedia", "20231101.ru", "data/wiki.txt", 5_000_000_000)
grab("wikimedia/wikisource", "20231201.ru", "data/books.txt", 4_500_000_000, 300)
# ~28-32 ГБ веба; берём сколько есть у датасета
grab("krysyuk/fineweb-2-russian-quality-full", "default", "data/web.txt", 32_000_000_000, 400)
EOF
```

Если у FineWeb-2 RU не хватит уникального объёма под 36 ГБ, добираем эпохами
(2 прохода) — фиксируем это в release notes.

### 1.2 Сборка корпуса с расширенным Q&A (10%)

```bash
python make_corpus_big.py --inputs data/wiki.txt data/books.txt data/web.txt \
    --hq-inputs data/wiki.txt data/books.txt \
    --out data --qa-share 0.10 --max-gb 0
```

`make_corpus_big.py` сам подтянет `qa_gen.py` (расширенные домены, Q&A с
калькулятором и датами, дедуп пар, слова из Википедии) и `qa_wiki.py`
(определения). Фильтр `keep_paragraph` режет абзацы с украинскими/белорусскими/
сербскими буквами (`ї є ґ ў ђ ћ џ`) и латиницей (>20% букв) — языковые примеси
FineWeb-2 RU. Кроме `corpus.txt` он соберёт `corpus_hq.txt` (Википедия +
Викитека + Q&A, без веба) — для cooldown-фазы в конце обучения.

### 1.3 Токенизатор + кодирование

```bash
python prepare_tokens.py --data data/corpus.txt --out work --vocab 16384 \
    --sample-chars 30000000 --workers 16
python prepare_tokens.py --data data/corpus_hq.txt --out work --tok work/bpe.json \
    --tokens-name tokens_hq --workers 16
```

Получим `work/bpe.json`, `work/tokens.npy` (uint16, ~14 ГБ на 7B токенов) и
`work/tokens_hq.npy` (~1.5B токенов высокого качества для cooldown).
Проверь вывод: `bytes/token` должно быть около 2–3 (16k-словарь), число
токенов в `tokens.npy` — ≈ 7,0B (если больше — это запас на cooldown).

### 1.4 Что везти на сервер

```
0.1/                    (весь код папки)
work/tokens.npy         (~14 ГБ)
work/tokens_hq.npy      (~3 ГБ)
work/bpe.json
```

Всё вместе удобно сложить в один архив и загрузить в облако, потом скачать
на ноде.

---

## 2. На ноде AMD (машина запущена, часы идут)

### 2.1 Проверка окружения (1–2 минуты)

```bash
python run_amd.py --mode env
```

Ожидаем: `torch 2.x`, `hip: 6.x`, `gpus: 8`, `MI300X, 192 GB`, `bf16: True`.
Если GPU не виден — проверь образ PyTorch ROCm и драйверы до того, как
тратить дальше часы.

### 2.2 Smoke: 200 шагов (~5–10 минут)

```bash
python run_amd.py --mode smoke --gpus 8 --micro-batch 8 --grad-accum 4 --seq 1024
```

Пишет в `work/smoke/`. Смотрим:
- `bf16: True`;
- скорость `tok/s` — при 8×MI300X ожидаемо ≥ 400k–800k tok/s суммарно
  (иначе общий прогон не влезет в бюджет);
- `vram` — должно быть заметно ниже 192 ГБ;
- loss за 200 шагов должен упасть (ориентир: 11–12 → 9–10 на случайных весах).

### 2.3 Пилот: 200M токенов (~800 шагов)

```bash
python run_amd.py --mode pilot --data work/tokens.npy --out work \
    --gpus 8 --micro-batch 8 --grad-accum 4 --seq 1024 --vocab 16384 \
    --pilot-tokens 2e8
```

Чекпоинт ложится в `work/model.pt`. Дальше full продолжит с него (`--resume`
включён, если не передать `--no-resume`).

### 2.4 Полный прогон: 7B токенов (~26 700 шагов)

```bash
python run_amd.py --mode full --data work/tokens.npy --out work \
    --gpus 8 --micro-batch 8 --grad-accum 4 --seq 1024 --vocab 16384 \
    --tokens 7e9 --save-every 250 --log-every 25
```

Если `vram` в smoke близко к 192 ГБ или скорость меньше ~300k tok/s суммарно —
передай `--micro-batch 4 --grad-accum 8` (тот же глобальный шаг).

Чекпойнт каждые 250 шагов — при обрыве сессии просто запусти команду снова,
она продолжит с последнего шага.

### 2.5 Экспорт и загрузка

```bash
python run_amd.py --mode export --out work
```

`work/model_weights.pt` (без оптимизатора) — забрать вместе с `work/bpe.json`
и логами. Если на ноде есть интернет — загрузить архив в облако/на свой диск.
`tokens_hq.npy` для cooldown pretrain_ddp.py найдёт сам рядом с `tokens.npy`
(или `--hq-data`), `--anneal-from 0.12` включён по умолчанию.

### 2.6 GGUF

На ноде (или локально) — после экспорта:

```bash
pip install gguf
python export_gguf.py --model work --out work/lowllm-0.1-f16.gguf
```

Дальше квантование штатными утилитами llama.cpp:

```bash
llama-quantize work/lowllm-0.1-f16.gguf work/lowllm-0.1-q8_0.gguf Q8_0
llama-quantize work/lowllm-0.1-f16.gguf work/lowllm-0.1-q4_k_m.gguf Q4_K_M
llama-tokenize -m work/lowllm-0.1-f16.gguf -p "Какая столица Франции?"
```

Сверь токенизацию `llama-tokenize` с `bpe.encode("Какая столица Франции?")`:
если разошлось — веса всё равно верны, правка экспорта токенизатора уходит
в 0.1.1. Инструменты `<calc>`/`<date>` в llama.cpp не работают (там некому
подставлять результат) — в README оговорено.

---

## 3. Бюджет по времени

| Этап | Часы | $ |
|---|---|---|
| env + smoke | 0,1–0,2 | $2–3 |
| пилот 200M | 0,1–0,2 | $2–3 |
| полный 7B | 1,5–3 | $24–48 |
| экспорт/скачивание | 0,2 | $3 |
| **итого** | **1,9–3,6** | **$31–57** |
| резерв | ≥ 2,5 ч | ≥ $40 |

При реальной скорости 400k tok/s полный прогон = 7e9 / 400k ≈ 4,9 часа —
близко к бюджету. Перед full оцени скорость по pilot: `7e9 / tok_s / 3600`
часов; если больше 4,5 ч — уменьшай до 5–6B токенов и фиксируй в release notes.

---

## 4. Типичные проблемы на AMD

| Симптом | Что делать |
|---|---|
| `HIP error` при старте | проверить `rocminfo`, драйверы, образ PyTorch ROCm |
| `nccl` недоступен | PyTorch ROCm использует RCCL; `torchrun` сам поднимет |
| OOM | `--micro-batch 4 --grad-accum 8` |
| bf16 False | выставить `torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction` либо обучать в fp16 с GradScaler (fallback) |
| Медленно (<300k tok/s) | проверить, что используется bf16, нет ли свопа, все 8 GPU в работе |
| Сессия оборвалась | перезапустить ту же команду — `--resume` подхватит `work/model.pt` |
