"""Один блокнот для Colab: скачать, собрать, обучить, проверить.

Запускается одной ячейкой:

    %run run_colab.py

Всё остальное делает сам: проверяет GPU, качает данные, собирает корпус,
кодирует, учит, считает бенчмарк и сохраняет результат на Drive.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------- настройки
PRESET = "0.0.6"
STEPS = 30000
BATCH = 6
GRAD_ACCUM = 2
SEQ = 512
WORKERS = 2

TARGET_GB = 0.7           # сколько символов ОТ ИСТОЧНИКОВ скачать
QA_SHARE = 0.20           # доля Q&A в корпусе
DRIVE = Path("/content/drive/MyDrive/low-llm-06")
WORK = Path("/content/work")          # обучение и кэш — на локальном диске
DATA = DRIVE / "data"


def sh(cmd):
    print(f"$ {cmd}", flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, shell=True)
    if r.returncode != 0:
        raise SystemExit(f"команда упала: {cmd}")
    print(f"  ok, {time.time() - t0:.0f}s", flush=True)


def step(n, title):
    print("\n" + "=" * 60, flush=True)
    print(f"  {n}. {title}", flush=True)
    print("=" * 60, flush=True)
    return time.time()


def gpu_report():
    try:
        import torch
        if not torch.cuda.is_available():
            print("GPU не найден! Runtime -> Change runtime type -> T4 GPU")
            raise SystemExit(1)
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name}, {p.total_memory / 2**30:.1f} GB VRAM")
    except ImportError:
        print("torch нет — установим при первом шаге")


def have_modules():
    return all(Path(f).exists() for f in ("pretrain.py", "bpe.py", "model.py"))


def download(name, repo, config, cap_bytes, out, min_len=0, tail=False):
    from datasets import load_dataset

    if out.exists() and out.stat().st_size > cap_bytes * 0.9:
        print(f"{name}: уже есть {out.stat().st_size / 1e9:.2f} GB, пропускаю")
        return

    print(f"{name}: качаю до {cap_bytes / 1e9:.1f} GB...", flush=True)
    ds = load_dataset(repo, config, split="train", streaming=True)
    n = 0
    t0 = time.time()
    with open(out, "w", encoding="utf-8") as f:
        for row in ds:
            t = row.get("text") or ""
            if min_len and len(t) < min_len:
                continue
            f.write(t)
            f.write("\n\n")
            n += len(t) + 2
            if n % 200_000_000 < len(t):
                print(f"  {n / 1e9:.2f} GB ({time.time() - t0:.0f}s)", flush=True)
            if n >= cap_bytes:
                break
    print(f"{name}: {out.stat().st_size / 1e9:.2f} GB, {time.time() - t0:.0f}s", flush=True)


def main():
    t_start = time.time()

    t = step(1, "проверка окружения")
    gpu_report()
    print(f"cwd: {Path.cwd()}")
    print("файлы:", ", ".join(sorted(p.name for p in Path('.').glob('*.py'))))
    if not have_modules():
        raise SystemExit("нет pretrain.py рядом — распакуй архив в корень /content")
    print(f"{time.time() - t:.0f}s")

    t = step(2, "Drive")
    if not DRIVE.exists():
        from google.colab import drive
        drive.mount("/content/drive")
    DRIVE.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    free = os.statvfs(DRIVE)
    free_gb = free.f_bavail * free.f_frsize / 2**30
    print(f"Drive: свободно {free_gb:.1f} GB")
    if free_gb < 0.6:
        raise SystemExit("на Drive меньше 600 МБ — модель некуда сохранить, освободи место")
    local = os.statvfs("/content")
    print(f"локальный диск: {local.f_bavail * local.f_frsize / 2**30:.0f} GB")
    print("модель учится локально, на Drive кладём только результат")

    import shutil

    if not (WORK / "model.pt").exists() and (DRIVE / "model.pt").exists():
        shutil.copy2(DRIVE / "model.pt", WORK / "model.pt")
        print("нашёл чекпоинт на Drive — продолжаю обучение с него")
    if not (WORK / "bpe.json").exists() and (DRIVE / "bpe.json").exists():
        shutil.copy2(DRIVE / "bpe.json", WORK / "bpe.json")
        print("взял словарь с Drive")

    t = step(3, "зависимости")
    sh("pip install -q datasets")
    print(f"{time.time() - t:.0f}s")

    t = step(4, "скачивание текстов")
    DATA.mkdir(exist_ok=True)
    wiki = DATA / "wiki.txt"
    books = DATA / "books.txt"
    web = DATA / "web.txt"

    for name, repo, config, cap, out, min_len in (
        ("Wikipedia RU", "wikimedia/wikipedia", "20231101.ru", int(TARGET_GB * 0.45 * 1e9), wiki, 0),
        ("Wikisource RU", "wikimedia/wikisource", "20231201.ru", int(TARGET_GB * 0.17 * 1e9), books, 300),
        ("FineWeb-2 RU (clean)", "krysyuk/fineweb-2-russian-quality-full", "default",
         int(TARGET_GB * 0.38 * 1e9), web, 400),
    ):
        try:
            download(name, repo, config, cap, out, min_len=min_len)
        except Exception as e:
            print(f"{name}: не скачался ({type(e).__name__}: {e}), продолжаю без него", flush=True)
    print(f"{time.time() - t:.0f}s")

    t = step(5, "сборка корпуса")
    marker = DATA / "corpus_v2.flag"
    if not marker.exists():
        removed = 0
        for old in list(DATA.glob("corpus*.txt")) + list(DATA.glob("prose_*.txt")):
            old.unlink()
            removed += 1
        marker.write_text("2", encoding="utf-8")
        print(f"старый корпус удалён ({removed} файлов), собираю заново")
    corpus = DATA / "corpus.txt"
    if corpus.exists() and corpus.stat().st_size > TARGET_GB * 0.4 * 1e9:
        print(f"корпус уже есть: {corpus.stat().st_size / 1e9:.2f} GB")
    else:
        sh(f"python make_corpus_big.py --inputs {wiki} {books} {web} "
           f"--out {DATA} --qa-share {QA_SHARE} --max-gb 0")
        produced = DATA / "corpus.txt"
        if not produced.exists():
            raise SystemExit("корпус не собрался")
        print(f"корпус: {produced.stat().st_size / 1e9:.2f} GB")
    print(f"{time.time() - t:.0f}s")

    t = step(6, "кодирование + обучение")
    cmd = (
        f"python pretrain.py --data {corpus} --out {WORK} "
        f"--preset {PRESET} --steps {STEPS} --seq {SEQ} "
        f"--batch {BATCH} --grad-accum {GRAD_ACCUM} --workers {WORKERS} "
        f"--save-every 100 --backup-dir {DRIVE}"
    )
    sh(cmd)
    print(f"{time.time() - t:.0f}s")

    t = step(7, "проверка")
    sh(f"python bench.py --model {WORK} --out {WORK}/bench.json")

    t = step(8, "сохранение на Drive")
    import torch

    # на Drive кладём только веса: без состояния оптимизатора файл вдвое меньше
    ck = torch.load(WORK / "model.pt", map_location="cpu")
    torch.save(
        {"state_dict": ck["state_dict"], "step": ck.get("step"), "config": ck.get("config")},
        DRIVE / "model.pt",
    )
    del ck
    print(f"  model.pt: {(DRIVE / 'model.pt').stat().st_size / 2**20:.0f} MB")

    for name in ("bpe.json", "bench.json"):
        src = WORK / name
        if src.exists():
            shutil.copy2(src, DRIVE / name)
            print(f"  {name}: {src.stat().st_size / 2**20:.1f} MB")
    print(f"{time.time() - t:.0f}s")

    print("\n" + "=" * 60)
    print(f"ВСЁ ГОТОВО за {(time.time() - t_start) / 60:.0f} минут")
    print(f"модель: {DRIVE}/model.pt")
    print(f"бенчмарк: {DRIVE}/bench.json")
    print("=" * 60)


if __name__ == "__main__":
    main()
