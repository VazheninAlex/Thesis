# -*- coding: utf-8 -*-
"""Скачивание и распаковка датасета MOVING (реальные данные, субъект 11)."""
import os
import subprocess
import urllib.request

MOVING_URL = "https://zenodo.org/records/12804784/files/edf.rar"


def find_subject_edf(data_dir, subject):
    data_dir = os.path.abspath(data_dir)
    for root, _, files in os.walk(data_dir):
        for f in files:
            if f.lower().endswith(".edf") and f"Subj_{subject:02d}_" in f:
                return os.path.join(root, f)
    return None


def extract_rar_7z(rar_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    cmd = ["7z", "x", "-y", "-o" + out_dir, rar_path]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode == 0


def download_moving(data_dir, subject):
    """Найти/скачать/распаковать edf.rar; вернуть путь к edf субъекта или None."""
    os.makedirs(data_dir, exist_ok=True)
    edf_path = find_subject_edf(data_dir, subject)
    if edf_path:
        print(f"[ok] найден EDF: {os.path.basename(edf_path)}")
        return edf_path

    rar_path = os.path.join(data_dir, "edf.rar")
    if not (os.path.exists(rar_path) and os.path.getsize(rar_path) > 50_000):
        print("[.] скачиваю edf.rar ...")
        req = urllib.request.Request(MOVING_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=300) as resp:
            with open(rar_path, "wb") as f:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
        print(f"[ok] edf.rar ({os.path.getsize(rar_path)/1e6:.1f} МБ)")

    if os.path.exists(rar_path) and os.path.getsize(rar_path) > 50_000:
        print("[.] распаковываю edf.rar через 7z ...")
        extract_dir = os.path.join(data_dir, "extracted")
        ok = extract_rar_7z(rar_path, extract_dir)
        if ok:
            edf_path = find_subject_edf(extract_dir, subject) or find_subject_edf(data_dir, subject)
            print(f"[ok] распаковано; EDF: {os.path.basename(edf_path) if edf_path else 'не найден'}")
        else:
            print("[!] не удалось распаковать. Установите 7-Zip или распакуйте вручную.")
    else:
        print(f"[!] edf.rar отсутствует/пуст. Скачайте по URL или распакуйте в {data_dir}")
        print(f"    {MOVING_URL}")

    if not edf_path:
        print("[!] вручную: распакуйте edf.rar в", data_dir, "или скачайте по URL")
        print(f"    {MOVING_URL}")
    return edf_path


if __name__ == "__main__":
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "datasets", "moving")
    os.makedirs(data_dir, exist_ok=True)
    edf_path = download_moving(data_dir, 11)
    print(f"EDF: {edf_path}")
