"""Визуализация 3D полей концентрации через ортогональные срезы.

Функции
-------
plot_slices         — три срединных среза (xy, xz, yz) в момент t
plot_slice_sequence — анимация одного среза во времени
plot_time_series_3d — масса и максимум концентрации vs время
plot_validation_3d  — сравнение срезов численного и аналитического решений
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)

plt.rcParams.update({
    "figure.dpi": 120,
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


# ---------------------------------------------------------------------------
# Три ортогональных среза
# ---------------------------------------------------------------------------

def plot_slices(
    C: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    t: float,
    ix: int | None = None,
    iy: int | None = None,
    iz: int | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Построить три срединных среза концентрации 3D поля.

    Args:
        C:          Поле концентрации (nx, ny, nz).
        x, y, z:    Координатные массивы.
        t:          Текущее время.
        ix,iy,iz:   Индексы срезов. None → середина.
        save_path:  Путь для сохранения PNG.
        show:       Показать окно.

    Returns:
        Figure.
    """
    nx, ny, nz = C.shape
    ix = ix if ix is not None else nx // 2
    iy = iy if iy is not None else ny // 2
    iz = iz if iz is not None else nz // 2

    vmax = float(C.max()) or 1.0

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Срез xy (z = z[iz])
    im0 = axes[0].pcolormesh(y, x, C[:, :, iz], cmap="hot_r",
                              shading="auto", vmin=0, vmax=vmax)
    axes[0].set_title(f"Срез xy  (z={z[iz]:.3f})")
    axes[0].set_xlabel("y"); axes[0].set_ylabel("x")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    # Срез xz (y = y[iy])
    im1 = axes[1].pcolormesh(z, x, C[:, iy, :], cmap="hot_r",
                              shading="auto", vmin=0, vmax=vmax)
    axes[1].set_title(f"Срез xz  (y={y[iy]:.3f})")
    axes[1].set_xlabel("z"); axes[1].set_ylabel("x")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    # Срез yz (x = x[ix])
    im2 = axes[2].pcolormesh(z, y, C[ix, :, :], cmap="hot_r",
                              shading="auto", vmin=0, vmax=vmax)
    axes[2].set_title(f"Срез yz  (x={x[ix]:.3f})")
    axes[2].set_xlabel("z"); axes[2].set_ylabel("y")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    fig.suptitle(f"3D срезы концентрации,  t = {t:.4f}", fontsize=12)
    fig.tight_layout()

    _finalize(fig, save_path, show)
    return fig


# ---------------------------------------------------------------------------
# Серия срезов во времени
# ---------------------------------------------------------------------------

def plot_slice_sequence(
    times: list[float],
    snapshots: list[np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    slice_axis: str = "z",
    n_frames: int = 6,
    save_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Показать серию срезов по одной из осей в разные моменты времени.

    Args:
        times, snapshots: Временные метки и поля (nx,ny,nz).
        x, y, z:          Координаты.
        slice_axis:       Ось среза: 'x', 'y' или 'z'.
        n_frames:         Число кадров.
        save_path, show:  Вывод.

    Returns:
        Figure.
    """
    n_frames = min(n_frames, len(times))
    indices  = np.linspace(0, len(times) - 1, n_frames, dtype=int)

    cols = min(3, n_frames)
    rows = (n_frames + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    axes_flat = np.array(axes).flatten()

    C_all = np.stack(snapshots)
    vmax  = float(C_all.max()) or 1.0

    for k, idx in enumerate(indices):
        ax  = axes_flat[k]
        C   = snapshots[idx]
        nx, ny, nz = C.shape

        if slice_axis == "z":
            iz = nz // 2
            im = ax.pcolormesh(y, x, C[:, :, iz], cmap="hot_r",
                               shading="auto", vmin=0, vmax=vmax)
            ax.set_xlabel("y"); ax.set_ylabel("x")
        elif slice_axis == "y":
            iy = ny // 2
            im = ax.pcolormesh(z, x, C[:, iy, :], cmap="hot_r",
                               shading="auto", vmin=0, vmax=vmax)
            ax.set_xlabel("z"); ax.set_ylabel("x")
        else:
            ix = nx // 2
            im = ax.pcolormesh(z, y, C[ix, :, :], cmap="hot_r",
                               shading="auto", vmin=0, vmax=vmax)
            ax.set_xlabel("z"); ax.set_ylabel("y")

        ax.set_title(f"t = {times[idx]:.4f}")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for ax in axes_flat[n_frames:]:
        ax.set_visible(False)

    fig.suptitle(f"Срезы по оси {slice_axis} — эволюция во времени", fontsize=12)
    fig.tight_layout()
    _finalize(fig, save_path, show)
    return fig


# ---------------------------------------------------------------------------
# Временной ряд (масса, максимум)
# ---------------------------------------------------------------------------

def plot_time_series_3d(
    times: list[float],
    snapshots: list[np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    save_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Построить суммарную массу и максимальную концентрацию vs время (3D).

    Args:
        times, snapshots: Временные метки и поля.
        x, y, z:          Координаты.
        save_path, show:  Вывод.

    Returns:
        Figure.
    """
    dx = x[1] - x[0] if len(x) > 1 else 1.0
    dy = y[1] - y[0] if len(y) > 1 else 1.0
    dz = z[1] - z[0] if len(z) > 1 else 1.0
    dV = dx * dy * dz

    masses = [float(np.sum(C) * dV) for C in snapshots]
    max_c  = [float(C.max()) for C in snapshots]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(times, masses, "b-o", markersize=3)
    ax1.set_xlabel("t"); ax1.set_ylabel("Суммарная масса")
    ax1.set_title("Сохранение массы (3D)")

    ax2.plot(times, max_c, "r-o", markersize=3)
    ax2.set_xlabel("t"); ax2.set_ylabel("max(C)")
    ax2.set_title("Максимальная концентрация (3D)")

    fig.tight_layout()
    _finalize(fig, save_path, show)
    return fig


# ---------------------------------------------------------------------------
# Валидационный график 3D (срезы)
# ---------------------------------------------------------------------------

def plot_validation_3d(
    C_num: np.ndarray,
    C_ana: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    t: float,
    save_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Сравнить численный и аналитический срезы по оси z.

    Args:
        C_num, C_ana: Поля (nx,ny,nz).
        x, y, z:      Координаты.
        t:            Время.
        save_path, show: Вывод.

    Returns:
        Figure.
    """
    iz   = C_num.shape[2] // 2
    err  = C_num[:, :, iz] - C_ana[:, :, iz]
    vmax = max(float(C_ana[:, :, iz].max()), float(C_num[:, :, iz].max())) or 1.0
    emax = float(np.max(np.abs(err))) or 1e-10

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ax, data, title, cmap, lo, hi in [
        (axes[0], C_num[:, :, iz], "Численное",    "hot_r",   0.0,  vmax),
        (axes[1], C_ana[:, :, iz], "Аналитическое","hot_r",   0.0,  vmax),
        (axes[2], err,             "Разность",      "RdBu_r", -emax, emax),
    ]:
        im = ax.pcolormesh(y, x, data, cmap=cmap, shading="auto",
                           vmin=lo, vmax=hi)
        ax.set_title(title); ax.set_xlabel("y"); ax.set_ylabel("x")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        f"3D валидация — срез z={z[iz]:.3f},  t = {t:.4f}", fontsize=12
    )
    fig.tight_layout()
    _finalize(fig, save_path, show)
    return fig


# ---------------------------------------------------------------------------
# Вспомогательная функция
# ---------------------------------------------------------------------------

def _finalize(
    fig: plt.Figure,
    save_path: str | Path | None,
    show: bool,
) -> None:
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
        logger.info("3D график сохранён: %s", path)
    if show:
        plt.show()
    plt.close(fig)
