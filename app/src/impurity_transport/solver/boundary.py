"""Применение граничных условий Дирихле для 2D и 3D полей концентрации."""

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def apply_dirichlet_2d(C: np.ndarray, bc: dict[str, Any]) -> np.ndarray:
    """Применить граничные условия Дирихле к 2D массиву концентрации.

    Индексация массива C имеет форму (nx, ny):
        - ось 0 → направление x (left=0, right=-1)
        - ось 1 → направление y (bottom=0, top=-1)

    Args:
        C:  Массив концентрации формы (nx, ny).
        bc: Словарь граничных условий из конфига.
            Обязательные ключи: 'left', 'right', 'bottom', 'top'.

    Returns:
        Массив C с применёнными граничными условиями (in-place).
    """
    C[0, :]  = float(bc["left"])    # x = x_min
    C[-1, :] = float(bc["right"])   # x = x_max
    C[:, 0]  = float(bc["bottom"])  # y = y_min
    C[:, -1] = float(bc["top"])     # y = y_max
    return C


def apply_dirichlet_3d(C: np.ndarray, bc: dict[str, Any]) -> np.ndarray:
    """Применить граничные условия Дирихле к 3D массиву концентрации.

    Индексация массива C имеет форму (nx, ny, nz):
        - ось 0 → x  (x_min=0, x_max=-1)
        - ось 1 → y  (y_min=0, y_max=-1)
        - ось 2 → z  (z_min=0, z_max=-1)

    Args:
        C:  Массив концентрации формы (nx, ny, nz).
        bc: Словарь граничных условий из конфига.
            Обязательные ключи: 'x_min', 'x_max', 'y_min', 'y_max',
            'z_min', 'z_max'.

    Returns:
        Массив C с применёнными граничными условиями (in-place).
    """
    C[0, :, :]  = float(bc["x_min"])
    C[-1, :, :] = float(bc["x_max"])
    C[:, 0, :]  = float(bc["y_min"])
    C[:, -1, :] = float(bc["y_max"])
    C[:, :, 0]  = float(bc["z_min"])
    C[:, :, -1] = float(bc["z_max"])
    return C


def apply_dirichlet(C: np.ndarray, bc: dict[str, Any], dims: int) -> np.ndarray:
    """Универсальный диспетчер: выбирает 2D или 3D версию.

    Args:
        C:    Массив концентрации.
        bc:   Словарь граничных условий.
        dims: Размерность задачи (2 или 3).

    Returns:
        Массив C с применёнными граничными условиями.

    Raises:
        ValueError: Если dims не равен 2 или 3.
    """
    if dims == 2:
        return apply_dirichlet_2d(C, bc)
    elif dims == 3:
        return apply_dirichlet_3d(C, bc)
    else:
        raise ValueError(f"dims должен быть 2 или 3, получено: {dims}")


# ---------------------------------------------------------------------------
# Граничные условия Неймана (нулевой поток ∂C/∂n = 0)
# ---------------------------------------------------------------------------

def apply_neumann_2d(C: np.ndarray, bc: dict[str, Any]) -> np.ndarray:
    """Применить ГУ Неймана (нулевой поток) к 2D массиву концентрации.

    Реализация первого порядка: C_граница = C_сосед.
    Работает in-place.

    Args:
        C:  Массив концентрации формы (nx, ny).
        bc: Словарь граничных условий (не используется, для единого интерфейса).

    Returns:
        Массив C с применёнными граничными условиями.
    """
    C[0, :]  = C[1, :]    # x = x_min
    C[-1, :] = C[-2, :]   # x = x_max
    C[:, 0]  = C[:, 1]    # y = y_min
    C[:, -1] = C[:, -2]   # y = y_max
    return C


def apply_neumann_3d(C: np.ndarray, bc: dict[str, Any]) -> np.ndarray:
    """Применить ГУ Неймана (нулевой поток) к 3D массиву концентрации.

    Args:
        C:  Массив концентрации формы (nx, ny, nz).
        bc: Словарь граничных условий (не используется).

    Returns:
        Массив C с применёнными граничными условиями.
    """
    C[0, :, :]  = C[1, :, :]
    C[-1, :, :] = C[-2, :, :]
    C[:, 0, :]  = C[:, 1, :]
    C[:, -1, :] = C[:, -2, :]
    C[:, :, 0]  = C[:, :, 1]
    C[:, :, -1] = C[:, :, -2]
    return C


def apply_bc_2d(C: np.ndarray, bc: dict[str, Any]) -> np.ndarray:
    """Диспетчер 2D: Дирихле или Нейман в зависимости от bc['type'].

    Args:
        C:  Массив концентрации (nx, ny).
        bc: Словарь граничных условий с ключом 'type'.

    Returns:
        Массив C с применёнными граничными условиями.

    Raises:
        ValueError: Если тип ГУ не поддерживается.
    """
    bc_type = bc.get("type", "dirichlet")
    if bc_type == "dirichlet":
        return apply_dirichlet_2d(C, bc)
    elif bc_type == "neumann":
        return apply_neumann_2d(C, bc)
    else:
        raise ValueError(f"Неизвестный тип граничных условий: '{bc_type}'")


def apply_bc_3d(C: np.ndarray, bc: dict[str, Any]) -> np.ndarray:
    """Диспетчер 3D: Дирихле или Нейман в зависимости от bc['type'].

    Args:
        C:  Массив концентрации (nx, ny, nz).
        bc: Словарь граничных условий с ключом 'type'.

    Returns:
        Массив C с применёнными граничными условиями.

    Raises:
        ValueError: Если тип ГУ не поддерживается.
    """
    bc_type = bc.get("type", "dirichlet")
    if bc_type == "dirichlet":
        return apply_dirichlet_3d(C, bc)
    elif bc_type == "neumann":
        return apply_neumann_3d(C, bc)
    else:
        raise ValueError(f"Неизвестный тип граничных условий: '{bc_type}'")
