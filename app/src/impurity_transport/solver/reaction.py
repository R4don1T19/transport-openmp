"""Вычисление члена реакции/источника R(C, x, t) = -λC + S(x,t).

Поддерживаемые типы источников:
    - 'gaussian'  : гауссов точечный источник
    - 'constant'  : равномерный источник по всей области
    - 'none'      : источник отсутствует
"""

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Публичный API
# ---------------------------------------------------------------------------

def compute_reaction_2d(
    C: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    t: float,
    config: dict[str, Any],
) -> np.ndarray:
    """Вычислить член реакции R для 2D поля.

    R(C, x, y, t) = -λ·C + S(x, y, t)

    Args:
        C:      Поле концентрации формы (nx, ny).
        X:      2D сетка координат x формы (nx, ny).
        Y:      2D сетка координат y формы (nx, ny).
        t:      Текущее время.
        config: Словарь конфигурации симуляции.

    Returns:
        Массив R той же формы, что и C.
    """
    reaction_cfg = config["reaction"]
    decay_rate: float = float(reaction_cfg.get("decay_rate", 0.0))

    R = -decay_rate * C

    source_cfg = reaction_cfg.get("source", {})
    if source_cfg.get("enabled", False):
        R += _source_2d(X, Y, t, source_cfg)
        logger.debug("Источник добавлен при t=%.4f", t)

    return R


def compute_reaction_3d(
    C: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    t: float,
    config: dict[str, Any],
) -> np.ndarray:
    """Вычислить член реакции R для 3D поля.

    R(C, x, y, z, t) = -λ·C + S(x, y, z, t)

    Args:
        C:      Поле концентрации формы (nx, ny, nz).
        X:      3D сетка координат x формы (nx, ny, nz).
        Y:      3D сетка координат y формы (nx, ny, nz).
        Z:      3D сетка координат z формы (nx, ny, nz).
        t:      Текущее время.
        config: Словарь конфигурации симуляции.

    Returns:
        Массив R той же формы, что и C.
    """
    reaction_cfg = config["reaction"]
    decay_rate: float = float(reaction_cfg.get("decay_rate", 0.0))

    R = -decay_rate * C

    source_cfg = reaction_cfg.get("source", {})
    if source_cfg.get("enabled", False):
        R += _source_3d(X, Y, Z, t, source_cfg)
        logger.debug("3D источник добавлен при t=%.4f", t)

    return R


# ---------------------------------------------------------------------------
# Внутренние функции источников
# ---------------------------------------------------------------------------

def _source_2d(
    X: np.ndarray,
    Y: np.ndarray,
    t: float,
    source_cfg: dict[str, Any],
) -> np.ndarray:
    """Вычислить 2D поле источника S(x, y, t).

    Args:
        X, Y:       Координатные сетки.
        t:          Текущее время.
        source_cfg: Подсловарь 'source' из конфига реакции.

    Returns:
        Массив источника формы (nx, ny).

    Raises:
        ValueError: Если тип источника не поддерживается.
    """
    src_type: str = source_cfg.get("type", "gaussian")

    if src_type == "gaussian":
        x0     = float(source_cfg["x0"])
        y0     = float(source_cfg["y0"])
        amp    = float(source_cfg.get("amplitude", 1.0))
        sigma  = float(source_cfg.get("sigma", 0.05))
        return amp * np.exp(
            -((X - x0) ** 2 + (Y - y0) ** 2) / (2.0 * sigma ** 2)
        )

    elif src_type == "constant":
        amp = float(source_cfg.get("amplitude", 1.0))
        return amp * np.ones_like(X)

    elif src_type == "none":
        return np.zeros_like(X)

    else:
        raise ValueError(
            f"Неизвестный тип источника: '{src_type}'. "
            "Допустимые: 'gaussian', 'constant', 'none'."
        )


def _source_3d(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    t: float,
    source_cfg: dict[str, Any],
) -> np.ndarray:
    """Вычислить 3D поле источника S(x, y, z, t).

    Args:
        X, Y, Z:    Координатные сетки.
        t:          Текущее время.
        source_cfg: Подсловарь 'source' из конфига реакции.

    Returns:
        Массив источника формы (nx, ny, nz).

    Raises:
        ValueError: Если тип источника не поддерживается.
    """
    src_type: str = source_cfg.get("type", "gaussian")

    if src_type == "gaussian":
        x0    = float(source_cfg["x0"])
        y0    = float(source_cfg["y0"])
        z0    = float(source_cfg["z0"])
        amp   = float(source_cfg.get("amplitude", 1.0))
        sigma = float(source_cfg.get("sigma", 0.05))
        return amp * np.exp(
            -((X - x0) ** 2 + (Y - y0) ** 2 + (Z - z0) ** 2)
            / (2.0 * sigma ** 2)
        )

    elif src_type == "constant":
        amp = float(source_cfg.get("amplitude", 1.0))
        return amp * np.ones_like(X)

    elif src_type == "none":
        return np.zeros_like(X)

    else:
        raise ValueError(
            f"Неизвестный тип источника: '{src_type}'. "
            "Допустимые: 'gaussian', 'constant', 'none'."
        )
