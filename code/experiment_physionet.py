# -*- coding: utf-8 -*-
"""Эксперимент 4.0: движение левой/правой рукой (PhysioNet eegmmidb) на SPD(2).

Запуск из code/: python experiment_physionet.py
Результат: панели A/B/C, средние точки, фазовые портреты, контраст, подбор окна.
"""
import os
import sys

import numpy as np
from scipy import signal as sps
from scipy.ndimage import gaussian_filter1d
import mne
from mne.datasets import eegbci
import matplotlib
# В ноутбучном/интерактивном окружении не переопределяем backend (иначе plt.show() не выведет фигуру).
try:
    _ip = get_ipython()
except NameError:
    _ip = None
if _ip is None:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from pyriemann.utils.base import logm, invsqrtm

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from src.signal import small_laplacian, bandpass
from src.geometry import riemann_mean, cov_traj_windowed, dist_riemann

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "datasets", "physionet")
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

RUNS = (3, 7, 11)
LAP = {"C3": ["FC3", "C5", "C1", "CP3"], "C4": ["FC4", "C6", "C2", "CP4"]}
LO, HI = 8.0, 30.0
WCOV_S, STEP_S = 1.0, 0.1
T = np.round(np.arange(-3.5, 7.8 + 1e-9, STEP_S), 3)
REST = (T >= -3.5) & (T <= -0.5)
MOVE_START, MOVE_END = 0.0, 4.1
PER = (T >= -0.5) & (T <= 7.8)
SUBJECTS = range(1, 21)
RED, BLUE = "#c0392b", "#2c6fbb"

_X_cache = {}


def read_band(path):
    """Малые лапласианы C3/C4, полоса 8-30 Гц -> (X (2, n_samp), fs, onsets, descs)."""
    key = path
    if key in _X_cache:
        return _X_cache[key]
    raw = mne.io.read_raw_edf(path, preload=True)
    eegbci.standardize(raw)
    fs = raw.info["sfreq"]
    names = raw.ch_names
    D = raw.get_data() * 1e6
    X = small_laplacian(D, names, LAP)
    X = bandpass(X, fs, LO, HI, order=4)
    onsets = np.asarray(raw.annotations.onset)
    descs = list(raw.annotations.description)
    _X_cache[key] = (X, fs, onsets, descs)
    return X, fs, onsets, descs


def cov_windows(X, fs, onsets, descs, wcov_s):
    """Ковариации окон по T1/T2 -> (Cw (n, n_win, 2, 2), lab)."""
    half = int(round(wcov_s * fs / 2))
    w = np.hanning(2 * half + 1)
    w /= w.sum()
    out, lab = [], []
    for o, d in zip(onsets, descs):
        if d not in ("T1", "T2"):
            continue
        c = np.round((o + T) * fs).astype(int)
        if c[0] - half < 0 or c[-1] + half >= X.shape[1]:
            continue
        seg = X[:, c[:, None] + np.arange(-half, half + 1)[None]]
        out.append(np.einsum("inl,jnl,l->nij", seg, seg, w))
        lab.append(d)
    return np.stack(out), lab


def build_Cw(wcov_s=WCOV_S):
    """Cw/isL/subj/S_IDS для заданной ширины окна."""
    Cw, lab, subj = [], [], []
    subjects = sorted(s for s in SUBJECTS if all(
        os.path.exists(os.path.join(DATA_DIR, f"S{s:03d}", f"S{s:03d}R{r:02d}.edf")) for r in RUNS))
    for s in subjects:
        for r in RUNS:
            path = os.path.join(DATA_DIR, f"S{s:03d}", f"S{s:03d}R{r:02d}.edf")
            X, fs, onsets, descs = read_band(path)
            C, l = cov_windows(X, fs, onsets, descs, wcov_s)
            Ri = invsqrtm(riemann_mean(C[:, REST].reshape(-1, 2, 2)))
            Cw.append(Ri @ C @ Ri)
            lab += l
            subj += [s] * len(l)
    Cw = np.concatenate(Cw)
    isL = np.array(lab) == "T1"
    subj = np.array(subj)
    S_IDS = np.unique(subj)
    return Cw, isL, subj, S_IDS


def means(Cw, isL):
    return Cw[isL].mean(0), Cw[~isL].mean(0)


sm = lambda a: gaussian_filter1d(a, 2, axis=0, mode="nearest")


def run_experiment():
    if not os.path.isdir(DATA_DIR):
        raise RuntimeError(f"Данные не найдены: {DATA_DIR}. Сначала запустите download_physionet (src/data/download_physionet.py)")

    Cw, isL, subj, S_IDS = build_Cw()
    print(f"субъектов {len(S_IDS)}, проб {len(isL)} (лев {isL.sum()}, прав {(~isL).sum()})")

    CL, CR = means(Cw, isL)
    R0 = riemann_mean(np.concatenate([CL[REST], CR[REST]]))
    Ri0 = invsqrtm(R0)

    def tan(C):
        S = logm(Ri0 @ C @ Ri0)
        return sm(np.stack([S[:, 0, 0], S[:, 1, 1], np.sqrt(2) * S[:, 0, 1]], 1))

    TL, TR = tan(CL), tan(CR)
    dL, dR, dLR = sm(dist_riemann(CL, R0)), sm(dist_riemann(CR, R0)), sm(dist_riemann(CL, CR))

    rng = np.random.default_rng(0)
    bL, bR = [], []
    for b in range(300):
        idx = np.concatenate([np.where(subj == s)[0] for s in rng.choice(S_IDS, len(S_IDS))])
        a, c = means(Cw[idx], isL[idx])
        bL.append(sm(dist_riemann(a, R0)))
        bR.append(sm(dist_riemann(c, R0)))
    bL, bR = np.array(bL), np.array(bR)

    perm = []
    for p in range(500):
        lp = isL.copy()
        for s in S_IDS:
            m = subj == s
            lp[m] = rng.permutation(lp[m])
        a, c = means(Cw, lp)
        perm.append(sm(dist_riemann(a, c)))
    perm = np.array(perm)
    thr = np.percentile(perm.max(1), 95)
    sig = dLR > thr
    print(f"R0: {np.round(R0, 3).tolist()}; порог перестановок: {thr:.3f}; значимых: {int(sig.sum())}")

    fig = plt.figure(figsize=(18, 6.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1, 1])
    a = fig.add_subplot(gs[0])
    lim = np.abs(np.r_[TL[PER, :2].ravel(), TR[PER, :2].ravel()]).max() * 1.15
    a.plot([-lim, lim], [-lim, lim], color="0.6", ls="--", lw=1)
    a.text(lim * .6, lim * .52, "одинаково в обоих\nполушариях", color="0.45", fontsize=9, rotation=45, ha="center", va="center")
    for Tt, col in [(TL, RED), (TR, BLUE)]:
        x, y, t = Tt[PER, 0], Tt[PER, 1], T[PER]
        a.plot(x, y, color=col, lw=2.8, zorder=3)
        for tm, mk in [(0.0, "o"), (MOVE_END, "s")]:
            i = int(np.argmin(abs(t - tm)))
            a.plot(x[i], y[i], mk, color=col, mec="k", ms=10, zorder=5)
        a.plot(x[-1], y[-1], "X", color=col, mec="k", ms=11, zorder=5)
        for tm in (1.0, 4.8, 6.3):
            i = int(np.argmin(abs(t - tm)))
            a.annotate("", xy=(x[i + 2], y[i + 2]), xytext=(x[i], y[i]),
                       arrowprops=dict(arrowstyle="-|>", color=col, lw=2, mutation_scale=20), zorder=4)
    a.axhline(0, color="0.8", lw=.8)
    a.axvline(0, color="0.8", lw=.8)
    a.set_xlim(-lim, lim)
    a.set_ylim(-lim, lim)
    a.set_aspect("equal")
    a.grid(alpha=.3)
    a.set_xlabel("log мощности C3")
    a.set_ylabel("log мощности C4")
    a.legend(handles=[Line2D([], [], color=RED, lw=2.8, label="левая рука"),
                      Line2D([], [], color=BLUE, lw=2.8, label="правая рука"),
                      Line2D([], [], marker="o", ls="", color="0.6", mec="k", ms=9, label="начало движения, 0 с"),
                      Line2D([], [], marker="s", ls="", color="0.6", mec="k", ms=9, label="конец движения, 4.1 с"),
                      Line2D([], [], marker="X", ls="", color="0.6", mec="k", ms=9, label="через период, 7.8 с")],
             fontsize=9, loc="lower right")
    a.set_title("Траектория в касательном пространстве", fontsize=11)

    a = fig.add_subplot(gs[1])
    for d, B, col, nm in [(dL, bL, RED, "левая рука"), (dR, bR, BLUE, "правая рука")]:
        a.fill_between(T, *np.percentile(B, [2.5, 97.5], 0), color=col, alpha=.18, lw=0)
        a.plot(T, d, color=col, lw=2.4, label=nm)
    a.axvspan(0, MOVE_END, color="0.88", zorder=0)
    a.text(MOVE_END / 2, .02, "движение", transform=a.get_xaxis_transform(), ha="center", va="bottom", fontsize=10)
    a.set_xlabel("время от начала движения, с")
    a.set_ylabel(r"$\delta_R\,(\bar C(t),\ \bar C_{покой})$")
    a.set_title("B. Риманово расстояние до покоя\n(полоса — 95% бутстрэп по субъектам)", fontsize=11)
    a.set_ylim(0, max(np.percentile(bL, 97.5, 0).max(), np.percentile(bR, 97.5, 0).max()) * 1.12)
    a.legend(fontsize=9, loc="upper right")
    a.grid(alpha=.3)

    a = fig.add_subplot(gs[2])
    a.fill_between(T, 0, np.percentile(perm, 95, 0), color="0.6", alpha=.35, lw=0, label="перестановки меток (95%)")
    a.axhline(thr, color="k", ls="--", lw=1.2, label="порог с поправкой на все моменты")
    a.plot(T, dLR, color="purple", lw=2.4, label="данные")
    a.fill_between(T, 0, dLR, where=sig, color="purple", alpha=.22, lw=0, label="значимо")
    a.axvspan(0, MOVE_END, color="0.88", zorder=0)
    a.text(MOVE_END / 2, .02, "движение", transform=a.get_xaxis_transform(), ha="center", va="bottom", fontsize=10)
    a.set_xlabel("время от начала движения, с")
    a.set_ylabel(r"$\delta_R\,(\bar C_{лев}(t),\ \bar C_{прав}(t))$")
    a.set_title("C. Различие состояний левой и правой руки\n(риманово расстояние между средними)", fontsize=11)
    a.set_ylim(0, max(dLR.max(), thr) * 1.55)
    a.legend(fontsize=8.5, loc="upper right", ncol=2)
    a.grid(alpha=.3)
    fig.suptitle(f"Реальная ЭЭГ, сжатие левого / правого кулака — PhysioNet eegmmidb, {len(S_IDS)} субъектов, "
                 f"{isL.sum()} + {(~isL).sum()} проб; лапласианы C3, C4; 8–30 Гц", fontsize=13)
    fig.tight_layout()

    fig.canvas.draw()
    bbox_inch = fig.axes[0].get_window_extent().transformed(fig.dpi_scale_trans.inverted()).expanded(1.28, 1.2)
    fig.savefig(os.path.join(OUT_DIR, "рис_панельA.png"), dpi=200, bbox_inches=bbox_inch)
    plt.show()

    # средняя точка при движении
    mv = (T >= 0.5) & (T <= 4.0)
    mL = TL[mv, :2].mean(0)
    mR = TR[mv, :2].mean(0)
    fig2, ax2 = plt.subplots(figsize=(5.6, 5.6))
    lim2 = 0.55
    ax2.set_xlim(-lim2, lim2)
    ax2.set_ylim(-lim2, lim2)
    ax2.axhline(0, color="0.7", lw=0.8)
    ax2.axvline(0, color="0.7", lw=0.8)
    ax2.plot([-lim2, lim2], [-lim2, lim2], color="0.6", ls="--", lw=1.2)
    ax2.text(0.40, 0.44, "по этой линии C3 = C4\n(одинаково в полушариях)", fontsize=8, color="0.4", rotation=45, ha="center", va="bottom")
    for vec, col, lbl in [(mL, RED, "левая рука"), (mR, BLUE, "правая рука")]:
        ax2.annotate("", xy=vec, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=2.6, mutation_scale=22))
        ax2.plot(*vec, "*", color=col, mec="k", ms=17, zorder=6)
        ax2.annotate(f"({vec[0]:.2f}, {vec[1]:.2f})", vec, textcoords="offset points", xytext=(8, 8), fontsize=9, color=col)
    ax2.plot(0, 0, "+", color="k", ms=18, mew=3, zorder=7)
    ax2.set_xlabel("s_C3:  <- ERD (левое полушарие) | log мощности | ERS ->")
    ax2.set_ylabel("s_C4:  <- ERD (правое полушарие) | log мощности | ERS ->")
    ax2.set_title("Средняя точка при движении (0.5–4.0 с): куда уходит каждая рука", fontsize=11)
    ax2.legend(handles=[Line2D([], [], color=RED, lw=2.6, label="левая рука"),
                        Line2D([], [], color=BLUE, lw=2.6, label="правая рука")], fontsize=9, loc="upper left")
    ax2.text(0.98, 0.03, "левая: ниже диагонали\n(C4 падает сильнее)\nправая: выше диагонали\n(C3 падает сильнее)",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=8, color="0.25")
    ax2.grid(alpha=0.3)
    fig2.tight_layout()
    plt.show()
    print(f"среднее при движении (C3, C4):  левая {np.round(mL, 3)}  |  правая {np.round(mR, 3)}")

    fig.savefig(os.path.join(OUT_DIR, "phase_physionet_panels.png"), dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    run_experiment()
