# -*- coding: utf-8 -*-
"""Эксперимент 5.0: MOVING (реальные данные), фазовые траектории ковариационных матриц.

Запуск из code/: python experiment_moving.py
"""
import os
import sys
import time
from collections import Counter

import numpy as np
from scipy import signal as sps
from scipy.ndimage import gaussian_filter1d
from matplotlib.collections import LineCollection
import matplotlib
# В ноутбучном/интерактивном окружении не переопределяем backend (иначе plt.show() не выведет фигуру).
try:
    _ip = get_ipython()
except NameError:
    _ip = None
if _ip is None:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from src.signal import bandpass, segment_epochs
from src.geometry import riemann_mean, tangent_vec_batch, cov_traj_windowed, fix_nan, make_spd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "datasets", "moving")
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

SUBJECT = 11
SFREQ = 500.0
PROBE_CH = ["C3", "C4", "Cz", "FC6", "CP2"]
LO, HI = 8.0, 30.0
WCOV_MS = 300
COV_STEP = 200

CLASS_NAMES = {"open_close": "open/close", "wrist_rotation": "wrist rotation",
               "finger_tapping": "finger tapping"}
CLASS_COLORS = {"open_close": "#c00000", "wrist_rotation": "#4C72B0", "finger_tapping": "#2ca02c"}
PHASES = [("rest", 0.0, 6.0), ("фикс", 6.0, 8.0), ("MI", 8.0, 14.0),
          ("фикс", 14.0, 16.0), ("ME", 16.0, 22.0), ("фикс", 22.0, 24.0), ("rest", 24.0, 30.0)]
REST_END = 6.0
ACT_MIN, ACT_MAX = 6.0, 24.0


def load_moving(data_dir, subject):
    import mne
    mne.set_log_level("ERROR")
    from src.data.download_moving import find_subject_edf
    edf = find_subject_edf(data_dir, subject)
    if not edf:
        raise RuntimeError(f"Нет EDF субъекта {subject} в {data_dir}. Запустите download_moving (src/data/download_moving.py)")
    raw = mne.io.read_raw_edf(edf, preload=True, verbose="ERROR")
    raw.set_channel_types({ch: "misc" for ch in ("X", "Y", "Z") if ch in raw.ch_names})
    return raw


def find_probe(raw, probe_ch):
    names = [str(n) for n in raw.ch_names]
    idx = []
    for c in probe_ch:
        cand = [i for i, n in enumerate(names) if n.startswith(c)]
        if not cand:
            raise ValueError(f"канал зонда '{c}' не найден")
        idx.append(cand[0])
    return idx


def parse_events(raw):
    TRIGGER_MAP = {
        "Trigger#1": ("open_close", "rest"), "Trigger#7": ("wrist_rotation", "rest"),
        "Trigger#13": ("finger_tapping", "rest"), "Trigger#3": ("open_close", "MI"),
        "Trigger#9": ("wrist_rotation", "MI"), "Trigger#15": ("finger_tapping", "MI"),
        "Trigger#5": ("open_close", "ME"), "Trigger#11": ("wrist_rotation", "ME"),
        "Trigger#17": ("finger_tapping", "ME"),
    }
    all_triggers = []
    for d, t in zip(raw.annotations.description, raw.annotations.onset):
        all_triggers.append((float(t), str(d).strip()))
    all_triggers.sort()
    events = []
    for tt, dd in all_triggers:
        if dd in TRIGGER_MAP:
            cls, phase = TRIGGER_MAP[dd]
            events.append((tt, cls, phase))
    return events


def main():
    raw = load_moving(DATA_DIR, SUBJECT)
    sfreq = float(raw.info["sfreq"])
    probe_idx = find_probe(raw, PROBE_CH)
    Xprobe = raw.get_data(picks=probe_idx)
    print(f"каналов:{len(PROBE_CH)} sfreq={sfreq}, зонд: {[raw.ch_names[i] for i in probe_idx]}")

    events = parse_events(raw)
    print(f"событий (rest/MI/ME): {len(events)} | по классам: {dict(Counter(c for _, c, _ in events))}")
    phase_times_by_class = {c: {p: [] for p in ("rest", "MI", "ME")}
                            for c in ["open_close", "wrist_rotation", "finger_tapping"]}
    for tt, cls, phase in events:
        phase_times_by_class[cls][phase].append(tt)
    for c in phase_times_by_class:
        for p in phase_times_by_class[c]:
            phase_times_by_class[c][p].sort()

    Xprobe_f = np.array([bandpass(ch, sfreq, LO, HI) for ch in Xprobe])
    EXT_TAIL = 6.0
    rest_events = sorted((t, c) for (t, c, p) in events if p == "rest")
    epochs_by_class, durations = segment_epochs(Xprobe_f, rest_events, sfreq, EXT_TAIL, min_dur=8.0, max_dur=45.0)
    epochs_by_class = {c: v for c, v in epochs_by_class.items() if v}
    if not epochs_by_class:
        raise RuntimeError("Не собралось эпох — проверьте триггеры/длину записи.")
    T_LEN = min(v[0].shape[1] for v in epochs_by_class.values())
    print("эпох по классам:", {c: len(v) for c, v in epochs_by_class.items()})

    # фазовые траектории (24-с триплет)
    WCOV3_MS = 1000.0
    COVSTEP3 = int(round(0.1 * sfreq))
    half3 = int(round(WCOV3_MS / 2000 * sfreq))

    def compute_phase(ep, smooth_win=9):
        if ep is None or len(ep) == 0:
            return None
        T = min(e.shape[1] for e in ep)
        ep = np.stack([e[:, :T] for e in ep])
        Cs_all = np.stack([cov_traj_windowed(ep[i], half3, COVSTEP3)[0] for i in range(ep.shape[0])])
        n_epoch, n_win, h_, _ = Cs_all.shape
        t_cov = np.arange(n_win) * COVSTEP3 + half3
        t_cov = t_cov / sfreq
        C_avg = np.zeros((n_win, h_, h_))
        for w in range(n_win):
            C_avg[w] = riemann_mean(Cs_all[:, w])
        C_avg = make_spd(C_avg)
        Rbar = riemann_mean(C_avg)
        p_t = tangent_vec_batch(C_avg, Rbar)
        base = p_t[t_cov < REST_END].mean(axis=0) if (t_cov < REST_END).any() else p_t.mean(axis=0)
        p_t = p_t - base
        p_sel = gaussian_filter1d(p_t, sigma=max(1.0, smooth_win / 3.0), mode="nearest", axis=0)
        mask = (t_cov >= ACT_MIN) & (t_cov <= ACT_MAX)
        p_active = p_sel[mask]
        p_cent = p_active - p_active.mean(axis=0)
        _, s, Vt = np.linalg.svd(p_cent, full_matrices=False)
        frac2 = (s[0]**2 + s[1]**2) / (s**2).sum() if (s**2).sum() > 0 else 0.0
        return p_sel @ Vt[0], p_sel @ Vt[1], t_cov, frac2, p_t

    res = {}
    for cls, ep in epochs_by_class.items():
        t0 = time.time()
        r = compute_phase(ep)
        res[cls] = r
        if r:
            _, _, tc, frac2, _ = r
            print(f"{cls}: доля 2 ПК={frac2:.3f}, точек={len(tc)}, {time.time()-t0:.1f} с")

    # 72-с полный цикл
    WCOV_72_MS = 1000.0
    COV_STEP_72 = int(round(0.5 * sfreq))
    SMOOTH_72 = 25
    EXT_TAIL_72 = 6.0
    half_72 = int(round(WCOV_72_MS / 2000 * sfreq))
    print(f"окно {2*half_72+1} отсч ~ {WCOV_72_MS:.0f} мс, шаг {COV_STEP_72} отсч, сглаж. {SMOOTH_72}, хвост +{EXT_TAIL_72:.0f} с")

    Xp = np.array([bandpass(ch, sfreq, LO, HI) for ch in Xprobe])
    rest_by_class = {}
    for (t, c, p) in events:
        if p == "rest":
            rest_by_class.setdefault(c, []).append(t)
    for c in rest_by_class:
        rest_by_class[c].sort()

    EPOCHS = {}
    for cls in rest_by_class:
        times = rest_by_class[cls]
        segs = []
        for j in range(len(times) - 1):
            t0, t1 = times[j], times[j + 1]
            dur = t1 - t0
            if not (60.0 < dur < 90.0):
                continue
            c0 = int(round(t0 * sfreq))
            c1 = int(round((t1 + EXT_TAIL_72) * sfreq))
            if c0 < 0 or c1 > Xp.shape[1] or c1 <= c0:
                continue
            seg = Xp[:, c0:c1].copy()
            b0, b1 = 0, int(round(1.0 * sfreq))
            if b1 > seg.shape[1]:
                b1 = seg.shape[1]
            seg -= seg[:, b0:b1].mean(axis=1, keepdims=True)
            segs.append(seg)
        if segs:
            T = min(s.shape[1] for s in segs)
            EPOCHS[cls] = np.stack([s[:, :T] for s in segs])

    if not EPOCHS:
        print("[!] Нет 72-с блоков — проверьте длину записи и триггеры.")
        return

    Cs_by_cls = {}
    for cls, ep in EPOCHS.items():
        Cs_by_cls[cls] = np.array([cov_traj_windowed(ep[i], half_72, COV_STEP_72)[0] for i in range(ep.shape[0])])
    n_win = Cs_by_cls[next(iter(EPOCHS))].shape[1]
    n_ch = Xp.shape[0]
    Cs_samples = np.concatenate([Cs_by_cls[c] for c in EPOCHS], axis=0)
    Rbar = riemann_mean(fix_nan(Cs_samples).reshape(-1, n_ch, n_ch))
    C_avg = np.zeros((n_win, n_ch, n_ch))
    for w in range(n_win):
        C_avg[w] = riemann_mean(fix_nan(Cs_samples[:, w]))
    C_avg = make_spd(C_avg)
    p_avg = tangent_vec_batch(C_avg, Rbar)
    t_cov = np.arange(n_win) * COV_STEP_72 + half_72
    t_cov = t_cov / sfreq
    base = p_avg[t_cov < 6.0].mean(axis=0) if (t_cov < 6.0).any() else p_avg.mean(axis=0)
    p_sel_72 = gaussian_filter1d(p_avg - base, sigma=max(1.0, SMOOTH_72 / 3.0), mode="nearest", axis=0)

    p_by_cls = {cls: p_sel_72 for cls in EPOCHS}
    P = np.concatenate([p_by_cls[c] for c in EPOCHS], axis=0)
    Pc = P - P.mean(axis=0)
    _, s, Vt = np.linalg.svd(Pc, full_matrices=False)
    frac2 = (s[0]**2 + s[1]**2) / (s**2).sum() if (s**2).sum() > 0 else 0.0
    curves = {cls: (p_by_cls[cls] @ Vt[0], p_by_cls[cls] @ Vt[1]) for cls in EPOCHS}

    plot_cls = "open_close" if "open_close" in EPOCHS else list(EPOCHS.keys())[0]
    t0_rest = phase_times_by_class[plot_cls]["rest"][0]
    marks = []
    for cls in EPOCHS:
        cname = CLASS_NAMES.get(cls, cls)
        for ph in ("MI", "ME", "rest"):
            for tt in phase_times_by_class[cls][ph]:
                dt = tt - t0_rest
                if 0.0 < dt <= t_cov[-1]:
                    marks.append((dt, f"{ph} {cname}"))
    marks.sort()

    rest_marks = []
    for cls in EPOCHS:
        cname = CLASS_NAMES.get(cls, cls)
        for tt in phase_times_by_class[cls]["rest"]:
            dt = tt - t0_rest
            if 1e-9 < dt <= t_cov[-1]:
                rest_marks.append((dt, f"rest {cname}"))
    rest_marks.sort()

    pc1, pc2 = curves[plot_cls]
    fig, ax = plt.subplots(figsize=(6.0, 6.0))
    pts = np.array([pc1, pc2]).T.reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap="viridis", linewidths=2.4)
    lc.set_array(t_cov[:-1])
    ax.add_collection(lc)
    cb = fig.colorbar(lc, ax=ax, fraction=0.046)
    cb.set_label("время от начала, с")
    ax.axhline(0, color="k", lw=1.0, ls="--")
    ax.axvline(0, color="k", lw=1.0, ls="--")
    ax.plot(pc1[0], pc2[0], "o", color="green", ms=9, mec="k", label="старт", zorder=6)
    ax.plot(pc1[-1], pc2[-1], "x", color="red", ms=10, mec="k", label="конец", zorder=6)
    ax.set_xlabel("Главная компонента 1")
    ax.set_ylabel("Главная компонента 2")
    ax.set_title(f"Полный цикл | Доля дисперсии={frac2:.2f}", fontsize=11)
    ax.legend(fontsize=7, loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "phase_trajectory_5_full_cycle.png"), dpi=200, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()
