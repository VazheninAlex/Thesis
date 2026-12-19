# -*- coding: utf-8 -*-
"""Генерация синтетического сигнала по протоколу MOVING (валидация метода, ground truth известен)."""
import numpy as np
from scipy import signal as sps

CLASSES = ["open_close", "wrist_rotation", "finger_tapping"]


def _bandpass(x, fs, lo, hi, order=3):
    ny = 0.5 * fs
    b, a = sps.butter(order, [lo / ny, hi / ny], btype="band")
    return sps.filtfilt(b, a, x)


def _znorm(a):
    return (a - a.mean(axis=1, keepdims=True)) / (a.std(axis=1, keepdims=True) + 1e-12)


def build_phase_covariances(channel_diag, mi_vec, me_vec, amp_mi, amp_me):
    """Ковариационные матрицы фаз: (cls, phase) -> SPD."""
    C_rest = np.diag(channel_diag)
    C_phase = {}
    for cls in CLASSES:
        C_phase[(cls, "rest")] = C_rest
        C_phase[(cls, "fix")] = C_rest
        C_phase[(cls, "MI")] = C_rest + amp_mi * np.outer(mi_vec[cls], mi_vec[cls])
        C_phase[(cls, "ME")] = C_rest + amp_me * np.outer(me_vec[cls], me_vec[cls])
    return C_phase


def generate_synthetic(rng, n_ch, sfreq, nblk, blk, trip, channel_diag, mi_vec, me_vec, amp_mi, amp_me, lo, hi):
    """Синтетический x (n_ch, T_total), события, phase_times. Возвращает кортеж."""
    total = int(nblk * blk * sfreq)
    white = rng.standard_normal((n_ch, total))
    s_band = np.array([_bandpass(w, sfreq, lo, hi) for w in white])
    s_band = _znorm(s_band)

    C_phase = build_phase_covariances(channel_diag, mi_vec, me_vec, amp_mi, amp_me)
    x_sig = np.zeros((n_ch, total))
    PHASE_SEGS = [(0, 6, "rest"), (6, 8, "fix"), (8, 14, "MI"), (14, 16, "fix"), (16, 22, "ME"), (22, 24, "fix")]
    for b in range(nblk):
        base = b * blk
        for j, cls in enumerate(CLASSES):
            t0 = base + j * trip
            for s0, s1, phase in PHASE_SEGS:
                i0 = int((t0 + s0) * sfreq)
                i1 = int((t0 + s1) * sfreq)
                L = np.linalg.cholesky(C_phase[(cls, phase)])
                x_sig[:, i0:i1] = L @ s_band[:, i0:i1]

    dc_uv = np.array([[150.0], [-120.0], [200.0], [80.0], [-60.0]])
    bnoise = 6.0 * _znorm(rng.standard_normal((n_ch, total)))
    Xprobe = (60.0 * x_sig + dc_uv + bnoise) * 1e-6
    Xprobe = Xprobe.astype(np.float64)

    events, all_triggers = [], []
    TRIGGER_BASE = {"open_close": 1, "wrist_rotation": 7, "finger_tapping": 13}
    for b in range(nblk):
        base = b * blk
        for j, cls in enumerate(CLASSES):
            t_rest = base + j * trip
            bt = TRIGGER_BASE[cls]
            for ph, dt, off in (("rest", 0.0, 0), ("MI", 8.0, 2), ("ME", 16.0, 4)):
                tt = t_rest + dt
                events.append((tt, cls, ph))
                all_triggers.append((tt, f"Trigger#{bt + off}"))

    phase_times_by_class = {"open_close": {"rest": [], "MI": [], "ME": []},
                            "wrist_rotation": {"rest": [], "MI": [], "ME": []},
                            "finger_tapping": {"rest": [], "MI": [], "ME": []}}
    for tt, cls, phase in events:
        phase_times_by_class[cls][phase].append(tt)
    for c in phase_times_by_class:
        for p in phase_times_by_class[c]:
            phase_times_by_class[c][p].sort()

    return Xprobe, events, all_triggers, phase_times_by_class


if __name__ == "__main__":
    import json
    import os

    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "datasets", "synthetic")
    os.makedirs(data_dir, exist_ok=True)

    rng = np.random.default_rng(0)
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

    Xprobe, events, all_triggers, phase_times_by_class = generate_synthetic(
        rng, 5, 500.0, 8, 72.0, 24.0, chan_diag, MI_VEC, ME_VEC, 0.8, 1.0, 8.0, 30.0)

    np.save(os.path.join(data_dir, "xprobe.npy"), Xprobe)
    with open(os.path.join(data_dir, "meta.json"), "w") as f:
        json.dump({"events": events, "all_triggers": all_triggers,
                   "phase_times_by_class": phase_times_by_class}, f, ensure_ascii=False, indent=2)
    print(f"сохранено: {data_dir}/xprobe.npy, форма {Xprobe.shape}")
