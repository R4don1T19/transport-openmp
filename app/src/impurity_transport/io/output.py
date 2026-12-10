"""Сохранение результатов симуляции в CSV-файлы."""

import csv
import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 2D вывод
# ---------------------------------------------------------------------------

def save_snapshot_2d(
    C: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    t: float,
    output_dir: str | Path,
    step: int,
) -> Path:
    """Сохранить срез 2D поля концентрации в CSV.

    Формат файла: строки — индексы x, столбцы — индексы y.
    Первая строка — значения y, первый столбец — значения x.

    Args:
        C:          Поле концентрации (nx, ny).
        x:          Координаты по x (nx,).
        y:          Координаты по y (ny,).
        t:          Текущее время.
        output_dir: Директория для сохранения.
        step:       Номер шага (используется в имени файла).

    Returns:
        Путь к сохранённому файлу.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"snapshot_2d_step{step:06d}_t{t:.4f}.csv"

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        # Заголовок: первая строка = "x\y" + значения y
        writer.writerow(["x\\y"] + [f"{yi:.6g}" for yi in y])
        for i, xi in enumerate(x):
            writer.writerow([f"{xi:.6g}"] + [f"{v:.6e}" for v in C[i, :]])

    logger.debug("Снимок 2D сохранён: %s", path)
    return path


def save_time_series_2d(
    times: list[float],
    snapshots: list[np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    output_dir: str | Path,
) -> Path:
    """Сохранить суммарные показатели по времени для 2D симуляции.

    Колонки: time, total_mass, max_concentration, mean_concentration.

    Args:
        times:      Список моментов времени.
        snapshots:  Список полей C (nx, ny).
        x, y:       Координатные сетки.
        output_dir: Директория для сохранения.

    Returns:
        Путь к сохранённому файлу.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "time_series_2d.csv"

    dx = x[1] - x[0] if len(x) > 1 else 1.0
    dy = y[1] - y[0] if len(y) > 1 else 1.0

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time", "total_mass", "max_concentration", "mean_concentration"])
        for t, C in zip(times, snapshots):
            mass = float(np.sum(C) * dx * dy)
            writer.writerow([
                f"{t:.6e}",
                f"{mass:.6e}",
                f"{float(C.max()):.6e}",
                f"{float(C.mean()):.6e}",
            ])

    logger.info("Временной ряд 2D сохранён: %s", path)
    return path


# ---------------------------------------------------------------------------
# 3D вывод
# ---------------------------------------------------------------------------

def save_snapshot_3d(
    C: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    t: float,
    output_dir: str | Path,
    step: int,
) -> Path:
    """Сохранить срез 3D поля концентрации в CSV (развёрнутый формат).

    Формат: колонки xi, yj, zk, C_value — по одной строке на узел.

    Args:
        C:          Поле концентрации (nx, ny, nz).
        x, y, z:    Координатные массивы.
        t:          Текущее время.
        output_dir: Директория для сохранения.
        step:       Номер шага.

    Returns:
        Путь к сохранённому файлу.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"snapshot_3d_step{step:06d}_t{t:.4f}.csv"

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y", "z", "C"])
        for i, xi in enumerate(x):
            for j, yj in enumerate(y):
                for k, zk in enumerate(z):
                    writer.writerow([
                        f"{xi:.6g}", f"{yj:.6g}", f"{zk:.6g}",
                        f"{C[i, j, k]:.6e}",
                    ])

    logger.debug("Снимок 3D сохранён: %s", path)
    return path


def save_time_series_3d(
    times: list[float],
    snapshots: list[np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    output_dir: str | Path,
) -> Path:
    """Сохранить суммарные показатели по времени для 3D симуляции.

    Args:
        times, snapshots: Временные метки и поля C.
        x, y, z:          Координатные массивы.
        output_dir:       Директория для сохранения.

    Returns:
        Путь к сохранённому файлу.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "time_series_3d.csv"

    dx = x[1] - x[0] if len(x) > 1 else 1.0
    dy = y[1] - y[0] if len(y) > 1 else 1.0
    dz = z[1] - z[0] if len(z) > 1 else 1.0

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time", "total_mass", "max_concentration", "mean_concentration"])
        for t, C in zip(times, snapshots):
            mass = float(np.sum(C) * dx * dy * dz)
            writer.writerow([
                f"{t:.6e}",
                f"{mass:.6e}",
                f"{float(C.max()):.6e}",
                f"{float(C.mean()):.6e}",
            ])

    logger.info("Временной ряд 3D сохранён: %s", path)
    return path
