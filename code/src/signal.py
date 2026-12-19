# -*- coding: utf-8 -*-
"""Обработка сигналов ЭЭГ: полосовой фильтр, малые лапласианы, нарезка эпох, сглаживание."""
import numpy as np
from scipy import signal as sps
from scipy.ndimage import gaussian_filter1d


def bandpass(x, fs, lo, hi, order=3):
    """Полосовой фильтр Баттерворта (8-30 Гц по умолчанию в вызывающем коде).

    x: (h, T) или 1D; возвращает отфильтрованный сигнал той же формы.
    """
    ny = 0.5 * fs
    if hi and lo:
        b, a = sps.butter(order, [lo / ny, hi / ny], btype="band")
    elif lo:
        b, a = sps.butter(order, lo / ny, btype="high")
    elif hi:
        b, a = sps.butter(order, hi / ny, btype="low")
    else:
        return x
    return sps.filtfilt(b, a, x)


def small_laplacian(D, ch_names, lap):
    """Малые лапласианы: subtract mean of neighbours from the centre channel.

    D: (n_channels, n_samp) в милливольтах (мкВ). lap: dict {centre: [neighbours]}.
    Returns: (len(lap), n_samp) array.
    """
    out = []
    for centre, nb in lap.items():
        out.append(D[ch_names.index(centre)] - D[[ch_names.index(n) for n in nb]].mean(0))
    return np.stack(out)


def segment_epochs(x, rest_events, sfreq, ext_tail, min_dur, max_dur):
    """Нарезать эпохи от rest до rest (или до следующего rest + хвост).

    x: (h, T) фильтрованный сигнал. rest_events: sorted [(time_s, class)].
    Возвращает epochs_by_class {cls: list[seg (h, n)]}, durations [с], и общую длину в отсчётах.
    """
    epochs_by_class = {}
    durations = []
    for i in range(len(rest_events) - 1):
        t0, cls = rest_events[i]
        t1 = rest_events[i + 1][0]
        dur = t1 - t0
        if not (min_dur < dur < max_dur):
            continue
        c0 = int(round(t0 * sfreq))
        c1 = int(round((t1 + ext_tail) * sfreq))
        if c0 < 0 or c1 > x.shape[1] or c1 <= c0:
            continue
        seg = x[:, c0:c1].copy()
        b0, b1 = 0, int(round(1.0 * sfreq))
        if b1 > seg.shape[1]:
            b1 = seg.shape[1]
        seg -= seg[:, b0:b1].mean(axis=1, keepdims=True)
        epochs_by_class.setdefault(cls, []).append(seg)
        durations.append(dur)
    return epochs_by_class, durations


def smooth_axis(x, sigma=2.0):
    """Гауссово сглаживание по первой оси (время), имена сохраняются."""
    return gaussian_filter1d(x, sigma, axis=0, mode="nearest")
