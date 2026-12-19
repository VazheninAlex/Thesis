# -*- coding: utf-8 -*-
"""Скачивание набора PhysioNet eegmmidb (EEG Motor Movement/Imagery).

История: прогоны 3, 7, 11 для субъектов 1..20.
"""
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

MIRRORS = [
    "https://physionet.org/files/eegmmidb/1.0.0",
    "https://archive.physionet.org/physiobank/database/eegmmidb",
]


def _fetch(sr, data_dir):
    s, r = sr
    d = os.path.join(data_dir, f"S{s:03d}")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"S{s:03d}R{r:02d}.edf")
    if os.path.exists(p) and os.path.getsize(p) > 100_000:
        return True
    for base in MIRRORS:
        for _ in range(2):
            try:
                url = f"{base}/S{s:03d}/S{s:03d}R{r:02d}.edf"
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=120) as resp, open(p + ".part", "wb") as f:
                    f.write(resp.read())
                os.replace(p + ".part", p)
                return True
            except Exception:
                time.sleep(2)
    return False


def download_physionet(data_dir, subjects, runs):
    """Скачать все файлы; вернуть True, если все на месте."""
    tasks = [(s, r) for s in subjects for r in runs]
    n_total = len(tasks)
    print(f"скачиваю {n_total} файлов (6 потоков), зеркала: из {', '.join(MIRRORS)}...", flush=True)
    res = {}
    with ThreadPoolExecutor(6) as ex:
        futs = {ex.submit(_fetch, sr, data_dir): sr for sr in tasks}
        for fut in as_completed(futs):
            sr = futs[fut]
            res[sr] = fut.result()
            status = "ok" if res[sr] else "ошибка"
            print(f"[{len(res)}/{n_total}] S{sr[0]:03d}R{sr[1]:02d}: {status}", flush=True)
    ok = sum(res.values())
    print(f"файлов на месте: {ok}/{n_total}")
    return ok == n_total


if __name__ == "__main__":
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "datasets", "physionet")
    os.makedirs(data_dir, exist_ok=True)
    download_physionet(data_dir, range(1, 21), (3, 7, 11))
