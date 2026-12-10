"""Визуализация 2D полей концентрации.

Функции
-------
plot_heatmap        — тепловая карта C(x,y) в момент t
plot_cross_section  — профиль вдоль x или y через заданную точку
plot_time_evolution — несколько кадров C(x,y) на одном рисунке
plot_time_series    — суммарная масса и максимум концентрации vs время
plot_validation     — сравнение численного и аналитического решений
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)

# Стиль по умолчанию
plt.rcParams.update({
    "figure.dpi":    120,
    "font.size":     10,
    "axes.grid":     True,
    "grid.alpha":    0.3,
})


# ---------------------------------------------------------------------------
# Тепловая карта
# ---------------------------------------------------------------------------

def plot_heatmap(
    C: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    t: float,
    title: str = "",
    save_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Отобразить тепловую карту концентрации C(x,y) в момент времени t.

    Args:
        C:         Поле концентрации (nx, ny).
        x, y:      Координатные массивы.
        t:         Текущее время.
        title:     Дополнительный заголовок.
        save_path: Путь для сохранения PNG. None — не сохранять.
        show:      Показать окно matplotlib.

    Returns:
        Объект Figure.
    """
    fig, ax = plt.subplots(figsize=(6, 5))

    im = ax.pcolormesh(
        y, x, C,
        cmap="hot_r",
        shading="auto",
        vmin=0.0,
        vmax=float(C.max()) or 1.0,
    )
    fig.colorbar(im, ax=ax, label="C (концентрация)")

    ax.set_xlabel("y")
    ax.set_ylabel("x")
    label = f"t = {t:.4f}"
    ax.set_title(f"{title}  {label}".strip())

    _finalize(fig, save_path, show)
    return fig


# ---------------------------------------------------------------------------
# Профиль вдоль сечения
# ---------------------------------------------------------------------------

def plot_cross_section(
    C: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    t: float,
    axis: str = "x",
    position: float = 0.5,
    C_analytical: np.ndarray | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Построить профиль концентрации вдоль сечения x=const или y=const.

    Args:
        C:            Поле концентрации (nx, ny).
        x, y:         Координатные массивы.
        t:            Время.
        axis:         'x' → сечение при x=position; 'y' → при y=position.
        position:     Координата сечения (0..1).
        C_analytical: Аналитическое решение для сравнения (nx, ny) или None.
        save_path:    Путь для сохранения.
        show:         Показать окно.

    Returns:
        Figure.
    """
    fig, ax = plt.subplots(figsize=(6, 4))

    if axis == "x":
        idx = int(np.argmin(np.abs(x - position)))
        coord = y
        profile_num = C[idx, :]
        xlabel, at_label = "y", f"x = {x[idx]:.3f}"
        if C_analytical is not None:
            profile_ana = C_analytical[idx, :]
    else:
        idx = int(np.argmin(np.abs(y - position)))
        coord = x
        profile_num = C[:, idx]
        xlabel, at_label = "x", f"y = {y[idx]:.3f}"
        if C_analytical is not None:
            profile_ana = C_analytical[:, idx]

    ax.plot(coord, profile_num, "b-", linewidth=1.5, label="Численное")
    if C_analytical is not None:
        ax.plot(coord, profile_ana, "r--", linewidth=1.5, label="Аналитическое")
        ax.legend()

    ax.set_xlabel(xlabel)
    ax.set_ylabel("C")
    ax.set_title(f"Профиль при {at_label},  t = {t:.4f}")

    _finalize(fig, save_path, show)
    return fig


# ---------------------------------------------------------------------------
# Эволюция во времени (несколько кадров)
# ---------------------------------------------------------------------------

def plot_time_evolution(
    times: list[float],
    snapshots: list[np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    n_frames: int = 6,
    save_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Показать равномерно распределённые кадры C(x,y,t) на одном рисунке.

    Args:
        times:      Список моментов времени.
        snapshots:  Список полей (nx, ny).
        x, y:       Координаты.
        n_frames:   Количество кадров для отображения.
        save_path:  Путь для сохранения.
        show:       Показать окно.

    Returns:
        Figure.
    """
    n_frames = min(n_frames, len(times))
    indices  = np.linspace(0, len(times) - 1, n_frames, dtype=int)

    cols = min(3, n_frames)
    rows = (n_frames + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    axes = np.array(axes).flatten()

    C_all = np.stack(snapshots)
    vmax  = float(C_all.max()) or 1.0

    for k, idx in enumerate(indices):
        ax = axes[k]
        im = ax.pcolormesh(
            y, x, snapshots[idx],
            cmap="hot_r", shading="auto",
            vmin=0.0, vmax=vmax,
        )
        ax.set_title(f"t = {times[idx]:.4f}")
        ax.set_xlabel("y"); ax.set_ylabel("x")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Скрыть лишние оси
    for ax in axes[n_frames:]:
        ax.set_visible(False)

    fig.suptitle("Эволюция концентрации C(x,y,t)", fontsize=12)
    fig.tight_layout()

    _finalize(fig, save_path, show)
    return fig


# ---------------------------------------------------------------------------
# Временной ряд (масса и максимум)
# ---------------------------------------------------------------------------

def plot_time_series(
    times: list[float],
    snapshots: list[np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    save_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Построить суммарную массу и максимальную концентрацию vs время.

    Args:
        times, snapshots: Временные метки и поля.
        x, y:             Координаты.
        save_path, show:  Вывод.

    Returns:
        Figure.
    """
    dx = x[1] - x[0] if len(x) > 1 else 1.0
    dy = y[1] - y[0] if len(y) > 1 else 1.0

    masses  = [float(np.sum(C) * dx * dy) for C in snapshots]
    max_c   = [float(C.max()) for C in snapshots]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(times, masses, "b-o", markersize=3)
    ax1.set_xlabel("t"); ax1.set_ylabel("Суммарная масса")
    ax1.set_title("Сохранение массы")

    ax2.plot(times, max_c, "r-o", markersize=3)
    ax2.set_xlabel("t"); ax2.set_ylabel("max(C)")
    ax2.set_title("Максимальная концентрация")

    fig.suptitle("Временные ряды 2D", fontsize=12)
    fig.tight_layout()

    _finalize(fig, save_path, show)
    return fig


# ---------------------------------------------------------------------------
# Валидационный график
# ---------------------------------------------------------------------------

def plot_validation(
    C_num: np.ndarray,
    C_ana: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    t: float,
    save_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Показать численное и аналитическое решения и их разность.

    Args:
        C_num:  Численное решение (nx, ny).
        C_ana:  Аналитическое решение (nx, ny).
        x, y:   Координаты.
        t:      Момент времени.
        save_path, show: Вывод.

    Returns:
        Figure.
    """
    error = C_num - C_ana
    vmax  = max(float(C_ana.max()), float(C_num.max())) or 1.0
    emax  = float(np.max(np.abs(error))) or 1e-10

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ax, data, title, cmap, lo, hi in [
        (axes[0], C_num, "Численное",   "hot_r",   0.0,  vmax),
        (axes[1], C_ana, "Аналитическое","hot_r",  0.0,  vmax),
        (axes[2], error, "Разность",     "RdBu_r", -emax, emax),
    ]:
        im = ax.pcolormesh(y, x, data, cmap=cmap, shading="auto",
                           vmin=lo, vmax=hi)
        ax.set_title(title); ax.set_xlabel("y"); ax.set_ylabel("x")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f"Сравнение с аналитикой,  t = {t:.4f}", fontsize=12)
    fig.tight_layout()

    _finalize(fig, save_path, show)
    return fig


# ---------------------------------------------------------------------------
# GIF-анимация
# ---------------------------------------------------------------------------

def make_animation_gif(
    times: list[float],
    snapshots: list[np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    output_path: str | Path,
    fps: int = 10,
    Vx: np.ndarray | None = None,
    Vy: np.ndarray | None = None,
    show_velocity: bool = False,
) -> "Path":
    """Создать GIF-анимацию из набора снимков концентрации.

    Args:
        times:        Список моментов времени (один на кадр).
        snapshots:    Список полей C(x,y) — (nx, ny) каждое.
        x, y:         Координатные массивы.
        output_path:  Путь к выходному GIF-файлу.
        fps:          Частота кадров (1–30).
        Vx, Vy:       Поле скорости (nx, ny). Используется при show_velocity=True.
        show_velocity: Наложить стрелки поля скорости на каждый кадр.

    Returns:
        Путь к созданному GIF-файлу (Path).
    """
    from pathlib import Path as _Path
    from matplotlib.animation import FuncAnimation, PillowWriter

    output_path = _Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    C_all = np.stack(snapshots)
    vmax  = float(C_all.max()) or 1.0

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.pcolormesh(y, x, snapshots[0], cmap="hot_r", shading="auto",
                       vmin=0.0, vmax=vmax)
    fig.colorbar(im, ax=ax, label="C")
    title_obj = ax.set_title(f"t = {times[0]:.4f}")
    ax.set_xlabel("y"); ax.set_ylabel("x")

    if show_velocity and Vx is not None and Vy is not None:
        step = max(1, min(len(x), len(y)) // 12)
        Xs, Ys = np.meshgrid(x[::step], y[::step], indexing="ij")
        ax.quiver(Ys, Xs, Vy[::step, ::step], Vx[::step, ::step],
                  color="cyan", alpha=0.6)

    def _update(k: int):
        im.set_array(snapshots[k].ravel())
        title_obj.set_text(f"t = {times[k]:.4f}")
        return [im, title_obj]

    anim = FuncAnimation(fig, _update, frames=len(snapshots),
                         blit=True, interval=max(40, 1000 // fps))
    writer = PillowWriter(fps=max(1, fps))
    anim.save(str(output_path), writer=writer)
    plt.close(fig)

    logger.info("GIF сохранён: %s (%d кадров, %d fps)",
                output_path, len(snapshots), fps)
    return output_path


# ---------------------------------------------------------------------------
# Тепловая карта с полем скорости
# ---------------------------------------------------------------------------

def plot_heatmap_with_velocity(
    C: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    Vx: np.ndarray,
    Vy: np.ndarray,
    t: float,
    title: str = "",
    save_path: str | Path | None = None,
    show: bool = False,
    quiver_step: int = 8,
) -> plt.Figure:
    """Тепловая карта концентрации с наложением поля скорости (quiver-стрелки).

    Args:
        C:           Поле концентрации (nx, ny).
        x, y:        Координатные массивы.
        Vx, Vy:      Компоненты поля скорости (nx, ny).
        t:           Текущее время.
        title:       Дополнительный заголовок.
        save_path:   Путь для сохранения. None — не сохранять.
        show:        Показать окно matplotlib.
        quiver_step: Прореживание сетки для стрелок (меньше = гуще).

    Returns:
        Figure.
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.pcolormesh(y, x, C, cmap="hot_r", shading="auto",
                       vmin=0.0, vmax=float(C.max()) or 1.0)
    fig.colorbar(im, ax=ax, label="C (концентрация)")

    s  = max(1, min(len(x), len(y)) // quiver_step)
    Xs, Ys = np.meshgrid(x[::s], y[::s], indexing="ij")
    ax.quiver(Ys, Xs, Vy[::s, ::s], Vx[::s, ::s], color="cyan", alpha=0.7)

    ax.set_xlabel("y"); ax.set_ylabel("x")
    ax.set_title(f"{title}  t = {t:.4f}".strip())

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
        logger.info("График сохранён: %s", path)
    if show:
        plt.show()
    plt.close(fig)
