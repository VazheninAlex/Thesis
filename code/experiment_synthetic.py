# -*- coding: utf-8 -*-
"""Эксперимент 6.0: синтетический сигнал по протоколу MOVING, ground truth известен.

Запуск из code/: python experiment_synthetic.py
"""
import os
import sys
import time

import numpy as np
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
from src.data.synthetic import generate_synthetic

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "datasets", "synthetic")
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

NCH = 5
CH_NAMES = ["C3", "C4", "Cz", "FC6", "CP2"]
SFREQ = 500.0
NBLK, BLK, TRIP = 8, 72.0, 24.0
SEED = 0
LO, HI = 8.0, 30.0

chan_diag = np.array([1.0, 1.1, 0.9, 1.2, 0.8])
MI_VEC = {
    "open_close": np.array([1.0, 0.4, 0.2, -0.3, 0.1]),
    "wrist_rotation": np.array([0.3, 1.0, 0.5, 0.1, -0.2]),
    "finger_tapping": np.array([0.2, -0.3, 0.9, 0.5, 0.3]),
}
ME_VEC = {
    "open_close": np.array([0.6, 1.0, 0.3, 0.1, -0.2]),
    "wrist_rotation": np.array([-0.2, 0.5, 1.0, 0.4, 0.2]),
    "finger_tapping": np.array([0.4, 0.2, 0.3, 1.0, 0.5]),
}
AMP_MI, AMP_ME = 0.8, 1.0

CLASS_NAMES = {"open_close": "open/close", "wrist_rotation": "wrist rotation",
               "finger_tapping": "finger tapping"}
REST_END = 6.0
ACT_MIN, ACT_MAX = 6.0, 24.0


def compute_phase(ep, half, step, sfreq, smooth_win=9):
    """Фазовая траектория по эпохам: окна -> среднее по эпохам -> log-map -> рецентровка -> PCA."""
    if ep is None or len(ep) == 0:
        return None
    T = min(e.shape[1] for e in ep)
    ep = np.stack([e[:, :T] for e in ep])
    n_epoch, h_, T = ep.shape

    Cs_all = np.stack([cov_traj_windowed(ep[i], half, step)[0] for i in range(n_epoch)])
    n_epoch, n_win, h_, _ = Cs_all.shape
    t_cov = np.arange(n_win) * step + half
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


def surrogate_fraction(seg_ref, n_win, n_ch, half, step, sfreq, rng, smooth_win=25, n_sur=10):
    """Суррогатный контроль: та же доля дисперсии на случайных стартах эпох.

    Берём эпохи ОДНОГО класса (seg_ref: (n_ep, n_ch, n_samples)), циклически сдвигаем
    каждую на случайный интервал (np.roll), повторяем конвейер и считаем долю 2 ПК.
    Это ломает фазовую структуру (MI/ME относительно rest), сохраняя статистику ковариаций.
    """
    n_ep = seg_ref.shape[0]
    fracs = []
    for _ in range(n_sur):
        shift = rng.uniform(0, 10.0, size=n_ep)
        ep_sur = np.stack([np.roll(seg_ref[i], int(shift[i] * sfreq), axis=1) for i in range(n_ep)])
        Cs_sur = fix_nan(np.array([cov_traj_windowed(ep_sur[i], half, step)[0] for i in range(n_ep)]))
        Rs = riemann_mean(Cs_sur.reshape(n_ep * n_win, n_ch, n_ch))
        ps = tangent_vec_batch(Cs_sur.reshape(n_ep * n_win, n_ch, n_ch), Rs).reshape(n_ep, n_win, -1)
        pt_s = ps.mean(axis=0)
        p_dc_s = gaussian_filter1d(pt_s - pt_s[:max(1, int(round(6.0 / (step / sfreq)))) + 1].mean(axis=0),
                                  sigma=max(1.0, smooth_win / 3.0), mode="nearest", axis=0)
        P_s = p_dc_s - p_dc_s.mean(axis=0)
        _, ss_, _ = np.linalg.svd(P_s, full_matrices=False)
        if (ss_**2).sum() > 0:
            fracs.append((ss_[0]**2 + ss_[1]**2) / (ss_**2).sum())
    return np.array(fracs)


def main():
    rng = np.random.default_rng(SEED)
    Xprobe, events, all_triggers, phase_times_by_class = generate_synthetic(
        rng, NCH, SFREQ, NBLK, BLK, TRIP, chan_diag, MI_VEC, ME_VEC, AMP_MI, AMP_ME, LO, HI)
    print(f"Xprobe: {Xprobe.shape}")
    print(f"событий (rest/MI/ME): {len(events)}")

    Xp = np.array([bandpass(ch, SFREQ, LO, HI) for ch in Xprobe])
    rest_events = sorted((t, c) for (t, c, p) in events if p == "rest")
    epochs_by_class, durations = segment_epochs(Xp, rest_events, SFREQ, ext_tail=6.0, min_dur=8.0, max_dur=45.0)
    print("эпох по классам (24-с триплеты):", {c: len(v) for c, v in epochs_by_class.items() if v})

    WCOV3_MS = 1000.0
    COVSTEP3 = int(round(0.1 * SFREQ))
    half3 = int(round(WCOV3_MS / 2000 * SFREQ))

    res = {}
    for cls, ep in epochs_by_class.items():
        if not ep:
            continue
        t0 = time.time()
        r = compute_phase(ep, half3, COVSTEP3, SFREQ)
        res[cls] = r
        if r:
            _, _, tc, frac2, _ = r
            print(f"{cls}: доля 2 ПК={frac2:.3f}, точек={len(tc)}, {time.time()-t0:.1f} с")

    # 72-с полный цикл
    WCOV_72_MS = 1000.0
    COV_STEP_72 = int(round(0.5 * SFREQ))
    SMOOTH_72 = 25
    EXT_TAIL_72 = 6.0
    half_72 = int(round(WCOV_72_MS / 2000 * SFREQ))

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
            c0 = int(round(t0 * SFREQ))
            c1 = int(round((t1 + EXT_TAIL_72) * SFREQ))
            if c0 < 0 or c1 > Xp.shape[1] or c1 <= c0:
                continue
            seg = Xp[:, c0:c1].copy()
            b0, b1 = 0, int(round(1.0 * SFREQ))
            if b1 > seg.shape[1]:
                b1 = seg.shape[1]
            seg -= seg[:, b0:b1].mean(axis=1, keepdims=True)
            segs.append(seg)
        if segs:
            T = min(s.shape[1] for s in segs)
            EPOCHS[cls] = np.stack([s[:, :T] for s in segs])

    if not EPOCHS:
        print("[!] Нет 72-с блоков.")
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
    t_cov = t_cov / SFREQ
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
    ax.set_title(f"(синтетика) Полный цикл | Доля дисперсии={frac2:.2f}", fontsize=11)
    ax.legend(fontsize=7, loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "phase_trajectory_6_full_cycle.png"), dpi=200, bbox_inches="tight")
    plt.show()

    # суррогатный контроль
    rng2 = np.random.default_rng(SEED)
    # Эпохи одного класса для сдвигов: берём класс с максимальным числом 72-с блоков.
    sur_cls = max(EPOCHS, key=lambda c: EPOCHS[c].shape[0])
    sur_fracs = surrogate_fraction(EPOCHS[sur_cls], n_win, n_ch, half_72, COV_STEP_72, SFREQ, rng2, n_sur=10)
    if len(sur_fracs):
        print(f"[суррогат] доля 2 ПК на случайных стартах: среднее={np.mean(sur_fracs):.3f} ± {np.std(sur_fracs):.3f}; "
              f"истина={frac2:.3f}")
        print("-> Если суррогаты ~ истине, 'доля дисперсии' не доказывает наличие структуры.")


if __name__ == "__main__":
    main()
