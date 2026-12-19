# -*- coding: utf-8 -*-
"""Построение фазовых траекторий: PCA, проекция, суррогатный контроль, вспомогательные функции."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .geometry import riemann_mean, tangent_vec_batch, cov_traj_windowed, fix_nan, make_spd


def smooth_p(p, win=5):
    """Гауссово сглаживание траектории по времени (axis=0), вдоль оси времени."""
    if win < 2 or p is None or len(p) < win:
        return p
    return gaussian_filter1d(p, sigma=max(1.0, win / 3.0), mode="nearest", axis=0)


def compute_phase(ep, half, step, sfreq, rest_end=6.0, act_min=6.0, act_max=24.0, smooth_win=9):
    """Фазовая траектория по эпохам: окна -> среднее по эпохам -> log-map -> рецентровка -> PCA.

    ep: list/array эпох (each (h, T)). Returns: (pc1, pc2, t_cov, frac2, p_t) or None.
    """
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

    base = p_t[t_cov < rest_end].mean(axis=0) if (t_cov < rest_end).any() else p_t.mean(axis=0)
    p_t = p_t - base

    p_sel = smooth_p(p_t, win=smooth_win)

    mask = (t_cov >= act_min) & (t_cov <= act_max)
    p_active = p_sel[mask]
    p_cent = p_active - p_active.mean(axis=0)
    _, s, Vt = np.linalg.svd(p_cent, full_matrices=False)
    frac2 = (s[0]**2 + s[1]**2) / (s**2).sum() if (s**2).sum() > 0 else 0.0
    return p_sel @ Vt[0], p_sel @ Vt[1], t_cov, frac2, p_t


def pca_project(p_t, mask, smooth_win=9):
    """PCA по активной части траектории -> (pc1, pc2, frac2, Vt)."""
    p_sel = smooth_p(p_t, win=smooth_win)
    p_active = p_sel[mask]
    p_cent = p_active - p_active.mean(axis=0)
    _, s, Vt = np.linalg.svd(p_cent, full_matrices=False)
    frac2 = (s[0]**2 + s[1]**2) / (s**2).sum() if (s**2).sum() > 0 else 0.0
    return p_sel @ Vt[0], p_sel @ Vt[1], frac2, Vt, s


def pca_frac_2D(p_t, mask):
    """Доля дисперсии первых двух ПК по активной части."""
    p_sel = smooth_p(p_t, win=9)
    p_cent = p_sel[mask] - p_sel[mask].mean(axis=0)
    _, s, _ = np.linalg.svd(p_cent, full_matrices=False)
    return (s[0]**2 + s[1]**2) / (s**2).sum() if (s**2).sum() > 0 else 0.0
