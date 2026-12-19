# -*- coding: utf-8 -*-
"""Риманова геометрия на SPD(h): ковариации окон, риманово среднее, касательные координаты."""
import numpy as np
from pyriemann.utils.mean import mean_covariance
from pyriemann.utils.tangentspace import tangent_space
from pyriemann.utils.base import logm, invsqrtm
from pyriemann.utils.distance import distance

REG_EPS = 1e-6


def make_spd(C):
    """Регуляризация Уиттакера: ковариация -> строго положительно определённая (SPD)."""
    dm = np.mean(C[..., np.arange(C.shape[-1]), np.arange(C.shape[-1])], axis=-1)
    return C + (REG_EPS * dm)[..., None, None] * np.eye(C.shape[-1])


def riemann_mean(Cs):
    """Риманово среднее SPD-матриц (metric='riemann'), с отбрасыванием не-конечных."""
    Cs = np.asarray(Cs)
    Cs = Cs[np.all(np.isfinite(Cs), axis=(-2, -1))]
    if len(Cs) == 0:
        return np.eye(Cs.shape[-1])
    return mean_covariance(make_spd(Cs), metric="riemann")


def tangent_vec_batch(Cs, R):
    """Касательные координаты vec√2 log(R^{-1/2} C R^{-1/2}) -> (n, h(h+1)/2)."""
    return tangent_space(make_spd(Cs), R, metric="riemann")


def cov_traj_windowed(x, half, step):
    """Скользящая ковариация окна C(t) = Σ w(τ)x(t+τ)x(t+τ)ᵀ (окно Ханна).

    x: (h, T) -> (Cs (n,h,h), centers (n,)).
    """
    h, T = x.shape
    L = 2 * half + 1
    wgt = np.hanning(L)
    wgt /= wgt.sum()
    n = max(0, (T - L) // step + 1)
    centers = np.arange(n) * step + half
    Cs = np.zeros((n, h, h))
    for k, c in enumerate(centers):
        seg = np.nan_to_num(x[:, c - half: c + half + 1], nan=0.0)
        Cs[k] = (seg * wgt) @ seg.T
    return Cs, centers


def fix_nan(C):
    """Заменить не-конечные ковариации на среднее по конечным, затем сделать SPD."""
    out = np.array(C, dtype=float)
    flat = out.reshape(-1, out.shape[-2], out.shape[-1])
    good = np.all(np.isfinite(flat), axis=(-2, -1))
    if not good.any():
        return make_spd(out)
    res = flat.copy()
    res[~good] = flat[good].mean(axis=0)
    return make_spd(res.reshape(out.shape))


def dist_riemann(A, B):
    """Риманово расстояние. B может быть одиночной матрицей или массивом той же формы, что A."""
    A = np.asarray(A)
    B = np.asarray(B)
    if A.ndim == 2:
        A = A[None]
    if B.ndim == 2:
        B = B[None]
    if A.shape[0] == B.shape[0]:
        return np.array([distance(A[i], B[i], metric="riemann") for i in range(A.shape[0])])
    return np.array([distance(A[i], B[0], metric="riemann") for i in range(A.shape[0])])


def whiten_to_identity(C, C_rest):
    """Whiten kovариации относительно покоя: C -> R_i^{-1/2} C R_i^{-1/2}, где R_i — покой."""
    Ri = invsqrtm(mean_covariance(C_rest, metric="riemann"))
    return Ri @ C @ Ri
