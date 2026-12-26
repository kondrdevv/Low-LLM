"""Быстрая загрузка/фильтрация 7B-данных для Low-LLM 0.1 на Linux-сервере.

Скачивает нужные parquet-файлы с HuggingFace (curl, параллельно), затем
фильтрует их в нескольких процессах и пишет data_raw/*.txt (абзацы через \\n\\n).

Используется из run_server.py; отдельный запуск не требуется.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

ARCHAIC_RE = re.compile(r"[ѣіѳѵїєґўђћџ]")
DIGIT_RE = re.compile(r"\d")
CYR_RE = re.compile(r"[А-Яа-яЁё]")
LAT_RE = re.compile(r"[A-Za-z]")
MIN_LEN = 200
MAX_LEN = 4000
UA = {"User-Agent": "LowLLM-DataPrep/1.0"}


def log(msg: str):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


class Dedup:
    def __init__(self, bits=1 << 29):
        self.mask = bits - 1
        self.data = bytearray(bits >> 3)

    def seen(self, text: str) -> bool:
        h = zlib.crc32(text.encode("utf-8", "ignore")) & self.mask
        i, b = h >> 3, 1 << (h & 7)
        if self.data[i] & b:
            return True
        self.data[i] |= b
        return False


def keep_paragraph(p: str) -> bool:
    n = len(p)
    if n < MIN_LEN or n > MAX_LEN:
        return False
    low = p.lower()
    if ARCHAIC_RE.search(low):
        return False
    if "http://" in low or "https://" in low:
        return False
    digits = len(DIGIT_RE.findall(p))
    if digits > n * 0.12:
        return False
    cyr = len(CYR_RE.findall(p))
    lat = len(LAT_RE.findall(p))
    letters = cyr + lat
    return bool(letters) and cyr >= letters * 0.8


def iter_paragraphs(text: str):
    buf: list[str] = []
    size = 0
    for line in text.splitlines():
        s = line.strip()
        if not s:
            if buf:
                p = " ".join(buf)
                if keep_paragraph(p):
                    yield p
                buf, size = [], 0
            continue
        buf.append(s)
        size += len(s)
        if size > MAX_LEN:
            p = " ".join(buf)
            if keep_paragraph(p):
                yield p[:MAX_LEN]
            buf, size = [], 0
    if buf:
        p = " ".join(buf)
        if keep_paragraph(p):
            yield p


def list_files(repo: str, path: str):
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main/{path}"
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=40) as r:
        data = json.loads(r.read().decode("utf-8"))
    files = [x for x in data if x.get("type") == "file"]
    files.sort(key=lambda x: x["path"])
    return files


def resolve_url(repo: str, path: str) -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/main/{path}"


def download(url: str, dest: Path, expected_size: int | None = None, retries: int = 4):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_size and dest.stat().st_size == expected_size:
        return
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            cmd = [
                "curl", "-L", "-sS", "--fail", "--retry", "3", "--retry-delay", "3",
                "-C", "-", "-o", str(dest), url,
            ]
            subprocess.run(cmd, check=True, timeout=1800)
            if expected_size and dest.stat().st_size != expected_size:
                raise RuntimeError(f"size {dest.stat().st_size} != {expected_size}")
            return
        except Exception as exc:  # noqa: BLE001
            log(f"download failed ({attempt}/{retries}) {dest.name}: {exc}")
            time.sleep(3 * attempt)
    raise RuntimeError(f"не скачался {url}")


def filter_parquet(pq_path: Path, out_path: Path, target_chars: int, row_groups=None, tag: str = ""):
    done = out_path.with_suffix(".done.json")
    if done.exists():
        try:
            info = json.loads(done.read_text(encoding="utf-8"))
            if int(info.get("chars", 0)) >= target_chars:
                log(f"[{tag}] уже готов: {out_path.name} {info['chars'] / 1e9:.2f}B chars")
                return int(info["chars"])
        except Exception:
            pass
    t0 = time.time()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(str(pq_path))
    if row_groups is None:
        row_groups = list(range(pf.num_row_groups))
    dd = Dedup()
    chars = 0
    written_bytes = 0
    last_log = t0
    with open(out_path, "wb", buffering=8 * 1024 * 1024) as out:
        stop = False
        for rg in row_groups:
            if stop:
                break
            for batch in pf.iter_batches(columns=["text"], batch_size=256, row_groups=[rg]):
                buf: list[str] = []
                blen = 0
                for text in batch.column(0).to_pylist():
                    if not text:
                        continue
                    for p in iter_paragraphs(text):
                        if dd.seen(p):
                            continue
                        buf.append(p)
                        blen += len(p) + 2
                        if blen >= 2_000_000:
                            block = ("\n\n".join(buf) + "\n\n").encode("utf-8")
                            out.write(block)
                            written_bytes += len(block)
                            chars += blen
                            buf, blen = [], 0
                            if chars >= target_chars:
                                stop = True
                                break
                            now = time.time()
                            if now - last_log >= 20:
                                log(f"[{tag}] {out_path.name}: {chars / 1e9:.2f}/{target_chars / 1e9:.2f}B chars, {chars / max(1e-6, now - t0) / 1e6:.2f}M chars/s")
                                last_log = now
                    if stop:
                        break
                if buf:
                    block = ("\n\n".join(buf) + "\n\n").encode("utf-8")
                    out.write(block)
                    written_bytes += len(block)
                    chars += blen
                if chars >= target_chars:
                    stop = True
                    break
    info = {"chars": chars, "bytes": out_path.stat().st_size, "seconds": round(time.time() - t0, 1)}
    done.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[{tag}] ГОТОВ {out_path.name}: {chars / 1e9:.2f}B chars, {out_path.stat().st_size / 1e9:.2f} GB, {(time.time() - t0) / 60:.1f} мин")
    return chars


def _worker(job: dict):
    try:
        log(f"[{job['tag']}] старт: {job['pq']} rows={job.get('rows')}")
        n = filter_parquet(Path(job["pq"]), Path(job["out"]), int(job["target"]), job.get("rows"), job["tag"])
        return {"tag": job["tag"], "ok": True, "chars": n}
    except Exception as exc:  # noqa: BLE001
        log(f"[{job['tag']}] ОШИБКА: {type(exc).__name__}: {exc}")
        return {"tag": job["tag"], "ok": False, "error": str(exc)}


def run_fetch(base: Path):
    raw_dir = base / "data_raw"
    pq_dir = raw_dir / "_pq"
    raw_dir.mkdir(parents=True, exist_ok=True)
    pq_dir.mkdir(parents=True, exist_ok=True)

    total_chars = 22_000_000_000
    web_total = int(total_chars * 0.66)
    wiki_total = int(total_chars * 0.12)
    books_total = int(total_chars * 0.12)
    web_share = 1_250_000_000

    # Какие файлы качаем
    fw_files = list_files("krysyuk/fineweb-2-russian-quality-full", "data/train")[:8]
    wiki_files = list_files("wikimedia/wikipedia", "20231101.ru")[:6]
    src_files = list_files("wikimedia/wikisource", "20231201.ru")

    fw_ok = []
    for i in range(len(fw_files)):
        ok = True
        for half in range(2):
            done = (raw_dir / f"web_{i * 2 + half}.txt").with_suffix(".done.json")
            try:
                chars = int(json.loads(done.read_text(encoding="utf-8")).get("chars", 0))
            except Exception:
                chars = 0
            if chars < web_share:
                ok = False
                break
        fw_ok.append(ok)

    wiki_done_total = 0
    for i in range(len(wiki_files)):
        done = raw_dir / f"wiki_{i}.done.json"
        try:
            wiki_done_total += int(json.loads(done.read_text(encoding="utf-8")).get("chars", 0))
        except Exception:
            pass
    books_done_total = 0
    for i in range(len(src_files)):
        done = raw_dir / f"books_{i}.done.json"
        try:
            books_done_total += int(json.loads(done.read_text(encoding="utf-8")).get("chars", 0))
        except Exception:
            pass

    downloads = []
    for i, f in enumerate(fw_files):
        if not fw_ok[i]:
            downloads.append((resolve_url("krysyuk/fineweb-2-russian-quality-full", f["path"]), pq_dir / f"fw_{i}.parquet", f["size"]))
    if wiki_done_total < wiki_total:
        for i, f in enumerate(wiki_files):
            downloads.append((resolve_url("wikimedia/wikipedia", f["path"]), pq_dir / f"wiki_{i}.parquet", f["size"]))
    if books_done_total < books_total:
        for i, f in enumerate(src_files):
            downloads.append((resolve_url("wikimedia/wikisource", f["path"]), pq_dir / f"books_{i}.parquet", f["size"]))

    log(f"скачиваю {len(downloads)} parquet-файлов ({sum(x[2] for x in downloads) / 1e9:.1f} GB)...")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(download, u, d, sz) for u, d, sz in downloads]
        for f in futs:
            f.result()
    log(f"скачано всё за {(time.time() - t0) / 60:.1f} мин")

    jobs = []
    # web: по 2 половины row groups на каждый из 6 шардов
    for i in range(len(fw_files)):
        p = pq_dir / f"fw_{i}.parquet"
        if not p.exists():
            continue
        nrg = pq.ParquetFile(str(p)).num_row_groups
        for half in range(2):
            rows = list(range(half * nrg // 2, (half + 1) * nrg // 2))
            jobs.append({
                "tag": f"web_{i * 2 + half}",
                "pq": str(p),
                "out": str(raw_dir / f"web_{i * 2 + half}.txt"),
                "target": web_share,
                "rows": rows,
            })

    # wiki: 2 воркера по 3 файла
    for w in range(2):
        group = [pq_dir / f"wiki_{w * 3 + j}.parquet" for j in range(3)]
        group = [g for g in group if g.exists()]
        if not group:
            continue
        # склеиваем список row groups по файлам через отдельные задачи нельзя один target на файл,
        # поэтому каждый файл — отдельная задача с долей target
        per = wiki_total // max(1, len(group))
        for g in group:
            tag = "wiki_" + g.stem.split("_")[1] + ("a" if w == 0 else "b")
            # используем имя файла как tag, чтобы не пересекались
            tag = "wiki_" + g.stem.split("_")[1]
            jobs.append({
                "tag": tag,
                "pq": str(g),
                "out": str(raw_dir / f"wiki_{g.stem.split('_')[1]}.txt"),
                "target": per,
                "rows": None,
            })

    # books: делим 19 файлов на 2 группы по размеру
    files_sorted = sorted([(f["size"], i) for i, f in enumerate(src_files)], reverse=True)
    groups = [[], []]
    sums = [0, 0]
    for size, i in files_sorted:
        gi = 0 if sums[0] <= sums[1] else 1
        groups[gi].append(i)
        sums[gi] += size
    for gi, idxs in enumerate(groups):
        for i in idxs:
            p = pq_dir / f"books_{i}.parquet"
            if not p.exists():
                continue
            jobs.append({
                "tag": f"books_{i}",
                "pq": str(p),
                "out": str(raw_dir / f"books_{i}.txt"),
                "target": books_total,
                "rows": None,
            })

    log(f"фильтрую {len(jobs)} задач в {min(10, len(jobs))} процессах...")
    t0 = time.time()
    results = []
    # до 10 параллельных процессов; CPU-bound фильтрация (сервер 20 vCPU / 240 GB)
    with ProcessPoolExecutor(max_workers=min(10, len(jobs))) as ex:
        futs = [ex.submit(_worker, j) for j in jobs]
        for f in futs:
            results.append(f.result())
    bad = [r for r in results if not r.get("ok")]
    if bad:
        raise RuntimeError(f"ошибки фильтрации: {bad}")
    log(f"фильтрация завершена за {(time.time() - t0) / 60:.1f} мин; файлов: {len(results)}")

    # удаляем parquet
    for u, d, sz in downloads:
        try:
            d.unlink()
        except OSError:
            pass
    log("parquet-файлы удалены")
