# -*- coding: utf-8 -*-
"""Скрипты загрузки и генерации данных экспериментов.

Каждый модуль — точка входа, вызывает соответствующий подмодуль `src.data.*`.
Большие данные кладутся в игнорируемую папку `git/data/` (см. `.gitignore`).
"""
from .download_physionet import download_physionet
from .download_moving import download_moving
from .synthetic import generate_synthetic, CLASSES, build_phase_covariances

__all__ = ["download_physionet", "download_moving", "generate_synthetic", "CLASSES", "build_phase_covariances"]
