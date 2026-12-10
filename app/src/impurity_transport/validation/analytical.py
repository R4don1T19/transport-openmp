"""Аналитические решения для валидации численной схемы.

Поддерживаемые решения
-----------------------
2D чистая диффузия (v=0, λ=0, S=0):
    C(x,y,t) = A · σ²/(σ²+D·t) · exp(-[(x-x0)²+(y-y0)²] / [2(σ²+D·t)])

2D адвекция-диффузия (v=const, λ=0, S=0):
    C(x,y,t) = A · σ²/(σ²+D·t)
               · exp(-[(x-x0-vx·t)²+(y-y0-vy·t)²] / [2(σ²+D·t)])

3D чистая диффузия:
    C(x,y,z,t) = A · [σ²/(σ²+D·t)]^{3/2}
               · exp(-[(x-x0)²+(y-y0)²+(z-z0)²] / [2(σ²+D·t)])

Все решения предполагают неограниченную область (Дирихле на далёких границах
вводит ошибку ~O(exp(-L²/4Dt)), которую контролируем заранее).
"""

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Аналитические решения
# ---------------------------------------------------------------------------

def gaussian_diffusion_2d(
    X: np.ndarray,
    Y: np.ndarray,
    t: float,
    x0: float,
    y0: float,
    amplitude: float,
    sigma: float,
    D: float,
) -> np.ndarray:
    """Аналитическое решение 2D диффузии из гауссова источника.

    Допущение: одинаковый коэффициент диффузии по обоим направлениям D.

    Args:
        X, Y:       Координатные сетки (nx, ny).
        t:          Текущее время (t > 0).
        x0, y0:     Центр начального пятна.
        amplitude:  Амплитуда A начального пятна.
        sigma:      Начальная ширина σ гауссианы.
        D:          Коэффициент диффузии.

    Returns:
        Поле концентрации (nx, ny).
    """
    if t <= 0:
        return amplitude * np.exp(
            -((X - x0) ** 2 + (Y - y0) ** 2) / (2.0 * sigma ** 2)
        )
    sigma2_t = sigma ** 2 + D * t
    prefactor = amplitude * (sigma ** 2 / sigma2_t)
    return prefactor * np.exp(
        -((X - x0) ** 2 + (Y - y0) ** 2) / (2.0 * sigma2_t)
    )


def gaussian_advdiff_2d(
    X: np.ndarray,
    Y: np.ndarray,
    t: float,
    x0: float,
    y0: float,
    amplitude: float,
    sigma: float,
    D: float,
    vx: float,
    vy: float,
) -> np.ndarray:
    """Аналитическое решение 2D адвекции-диффузии (v=const, λ=0).

    Args:
        X, Y:       Координатные сетки.
        t:          Текущее время.
        x0, y0:     Центр начального пятна.
        amplitude:  Амплитуда.
        sigma:      Начальная ширина σ.
        D:          Коэффициент диффузии (Dx=Dy=D).
        vx, vy:     Компоненты скорости.

    Returns:
        Поле концентрации (nx, ny).
    """
    if t <= 0:
        return amplitude * np.exp(
            -((X - x0) ** 2 + (Y - y0) ** 2) / (2.0 * sigma ** 2)
        )
    sigma2_t = sigma ** 2 + D * t
    cx = x0 + vx * t
    cy = y0 + vy * t
    prefactor = amplitude * (sigma ** 2 / sigma2_t)
    return prefactor * np.exp(
        -((X - cx) ** 2 + (Y - cy) ** 2) / (2.0 * sigma2_t)
    )


def gaussian_diffusion_3d(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    t: float,
    x0: float,
    y0: float,
    z0: float,
    amplitude: float,
    sigma: float,
    D: float,
) -> np.ndarray:
    """Аналитическое решение 3D диффузии из гауссова источника.

    Args:
        X, Y, Z:    Координатные сетки (nx, ny, nz).
        t:          Текущее время.
        x0,y0,z0:   Центр начального пятна.
        amplitude:  Амплитуда.
        sigma:      Начальная ширина σ.
        D:          Коэффициент диффузии (изотропный).

    Returns:
        Поле концентрации (nx, ny, nz).
    """
    if t <= 0:
        return amplitude * np.exp(
            -((X - x0) ** 2 + (Y - y0) ** 2 + (Z - z0) ** 2)
            / (2.0 * sigma ** 2)
        )
    sigma2_t = sigma ** 2 + D * t
    prefactor = amplitude * (sigma ** 2 / sigma2_t) ** 1.5
    return prefactor * np.exp(
        -((X - x0) ** 2 + (Y - y0) ** 2 + (Z - z0) ** 2) / (2.0 * sigma2_t)
    )


# ---------------------------------------------------------------------------
# Метрики ошибки
# ---------------------------------------------------------------------------

@dataclass
class ValidationResult:
    """Результат сравнения численного и аналитического решений."""
    t: float
    l2_error: float        # L2-норма ошибки
    l2_relative: float     # Относительная L2-норма
    linf_error: float      # L∞-норма ошибки
    linf_relative: float   # Относительная L∞-норма
    mass_numerical: float  # Суммарная масса (численная)
    mass_analytical: float # Суммарная масса (аналитическая)
    mass_error_pct: float  # Относительная ошибка массы, %


def compute_errors(
    C_num: np.ndarray,
    C_ana: np.ndarray,
    t: float,
    dx: float,
    dy: float,
    dz: float = 1.0,
) -> ValidationResult:
    """Вычислить нормы ошибки между численным и аналитическим решениями.

    Args:
        C_num:       Численное решение.
        C_ana:       Аналитическое решение.
        t:           Текущее время.
        dx, dy, dz:  Шаги сетки (dz=1 для 2D).

    Returns:
        ValidationResult с набором метрик.
    """
    dV = dx * dy * dz
    diff = C_num - C_ana

    l2_err  = float(np.sqrt(np.sum(diff ** 2) * dV))
    l2_ana  = float(np.sqrt(np.sum(C_ana ** 2) * dV))
    linf_err = float(np.max(np.abs(diff)))
    linf_ana = float(np.max(np.abs(C_ana))) + 1e-300

    mass_num = float(np.sum(C_num) * dV)
    mass_ana = float(np.sum(C_ana) * dV)
    mass_err_pct = abs(mass_num - mass_ana) / (abs(mass_ana) + 1e-300) * 100.0

    result = ValidationResult(
        t=t,
        l2_error=l2_err,
        l2_relative=l2_err / (l2_ana + 1e-300),
        linf_error=linf_err,
        linf_relative=linf_err / linf_ana,
        mass_numerical=mass_num,
        mass_analytical=mass_ana,
        mass_error_pct=mass_err_pct,
    )

    logger.info(
        "Валидация t=%.4f: L2_rel=%.3e, Linf_rel=%.3e, mass_err=%.2f%%",
        t, result.l2_relative, result.linf_relative, mass_err_pct,
    )
    return result


def print_validation_report(results: list[ValidationResult]) -> None:
    """Вывести таблицу с результатами валидации."""
    header = (
        f"{'t':>8} | {'L2':>10} | {'L2_rel':>10} | "
        f"{'Linf':>10} | {'mass_err%':>10}"
    )
    sep = "-" * len(header)
    print(sep)
    print("  РЕЗУЛЬТАТЫ ВАЛИДАЦИИ")
    print(sep)
    print(header)
    print(sep)
    for r in results:
        print(
            f"{r.t:8.4f} | {r.l2_error:10.3e} | {r.l2_relative:10.3e} | "
            f"{r.linf_error:10.3e} | {r.mass_error_pct:10.3f}"
        )
    print(sep)


# ---------------------------------------------------------------------------
# Высокоуровневые функции валидации
# ---------------------------------------------------------------------------

def convergence_study_2d(
    solver_class: Any,
    base_config: dict[str, Any],
    grid_sizes: tuple[int, ...] = (9, 17, 33, 65),
    t_end: float = 0.05,
    sigma: float = 0.12,
) -> list[dict]:
    """Исследование сходимости 2D методом изготовленного решения.

    Использует начальное условие ``C0(x,y) = cos(2px)·cos(2py)``,
    для которого точное решение уравнения диффузии на [0,1]² c
    Нейман-ГУ (нулевой поток) известно аналитически::

        C(x,y,t) = exp(-8p²·D·t) · cos(2px) · cos(2py)

    Это исключает ошибку несоответствия ГУ и позволяет наблюдать
    чистый порядок сходимости O(h²) схемы ADI.

    Args:
        solver_class: Класс Solver2D.
        base_config:  Базовый конфиг симуляции (копируется, не изменяется).
        grid_sizes:   Кортеж числа узлов (nx=ny). Нечётные числа (9,17,33,65)
                      дают точное совпадение с серединой области.
        t_end:        Конец симуляции.
        sigma:        Не используется (оставлен для совместимости API).

    Returns:
        Список словарей с ключами:
            'n'      — число узлов (nx = ny),
            'h'      — шаг сетки,
            'l2'     — L2-норма абсолютной ошибки,
            'linf'   — L∞-норма абсолютной ошибки,
            'l2_rel' — относительная L2-норма.
    """
    import copy
    results: list[dict] = []

    # Фиксируем малый dt для всех сеток: 40 шагов
    # → временна́я ошибка O((t_end/40)²) << пространственной O(h²)
    dt_fixed = t_end / 40.0

    for n in grid_sizes:
        cfg = copy.deepcopy(base_config)

        cfg["grid"]["nx"] = n
        cfg["grid"]["ny"] = n
        cfg["time"]["t_start"] = 0.0
        cfg["time"]["t_end"] = t_end
        cfg["time"]["dt"] = dt_fixed
        cfg["time"]["adaptive_dt"] = False
        cfg["velocity"]["vx"] = 0.0
        cfg["velocity"]["vy"] = 0.0
        cfg["velocity"]["type"] = "uniform"
        cfg["reaction"]["decay_rate"] = 0.0
        cfg["reaction"].setdefault("source", {})["enabled"] = False

        # Нейман: ∂C/∂n=0, точно выполняется для cos(2px)·cos(2py)
        cfg["boundary_conditions"] = {"type": "neumann"}

        # Произвольное ненулевое IC (будет заменено ниже)
        cfg["initial_condition"] = {"type": "uniform", "amplitude": 1.0}

        solver = solver_class(cfg)
        D = float(cfg["diffusion"]["Dx"])

        # Изготовленное решение: C0 = cos(2px)·cos(2py)
        solver.C = np.cos(2.0 * np.pi * solver.X) * np.cos(2.0 * np.pi * solver.Y)

        C_final, times, snapshots = solver.run()
        t_act = times[-1]

        # Точное решение: C(t) = exp(-8p²·D·t)·cos(2px)·cos(2py)
        C_ana = (np.exp(-8.0 * np.pi ** 2 * D * t_act)
                 * np.cos(2.0 * np.pi * solver.X)
                 * np.cos(2.0 * np.pi * solver.Y))

        err = compute_errors(C_final, C_ana, t_act, solver.dx, solver.dy)
        h = (solver.dx + solver.dy) / 2.0

        results.append({
            "n": n,
            "h": h,
            "l2": err.l2_error,
            "linf": err.linf_error,
            "l2_rel": err.l2_relative,
        })
        logger.info(
            "Сходимость n=%d: h=%.4f, L2=%.3e, L2_rel=%.3e",
            n, h, err.l2_error, err.l2_relative,
        )

    return results


def validate_2d_diffusion(
    solver_class: Any,
    config: dict[str, Any],
    sigma: float = 0.08,
    val_times: list[float] | None = None,
) -> list[ValidationResult]:
    """Запустить 2D симуляцию и сравнить с аналитическим решением.

    Параметры задачи подбираются автоматически: v=0, λ=0, S=0.

    Args:
        solver_class: Класс Solver2D.
        config:       Конфиг симуляции (изменяется локально).
        sigma:        Ширина начального гауссиана.
        val_times:    Моменты времени для проверки. По умолчанию — конец симуляции.

    Returns:
        Список ValidationResult.
    """
    import copy
    cfg = copy.deepcopy(config)

    # Переопределяем параметры для чистой диффузии
    cfg["velocity"]["vx"] = 0.0
    cfg["velocity"]["vy"] = 0.0
    cfg["reaction"]["decay_rate"] = 0.0
    cfg["reaction"]["source"]["enabled"] = False

    dom = cfg["domain"]
    cx = (dom["x_min"] + dom["x_max"]) / 2.0
    cy = (dom["y_min"] + dom["y_max"]) / 2.0

    cfg["initial_condition"] = {
        "type": "gaussian",
        "x0": cx, "y0": cy, "amplitude": 1.0,
        "sigma_x": sigma, "sigma_y": sigma,
    }

    D  = float(cfg["diffusion"]["Dx"])
    dx = (dom["x_max"] - dom["x_min"]) / (cfg["grid"]["nx"] - 1)
    dy = (dom["y_max"] - dom["y_min"]) / (cfg["grid"]["ny"] - 1)

    solver = solver_class(cfg)
    C_final, times, snapshots = solver.run()

    if val_times is None:
        val_times = [times[-1]]

    results: list[ValidationResult] = []
    for t_val in val_times:
        # Ближайший снимок
        idx = int(np.argmin(np.abs(np.array(times) - t_val)))
        C_num = snapshots[idx]
        t_act = times[idx]

        C_ana = gaussian_diffusion_2d(
            solver.X, solver.Y, t_act, cx, cy, 1.0, sigma, D
        )
        results.append(compute_errors(C_num, C_ana, t_act, dx, dy))

    return results


def validate_2d_advdiff(
    solver_class: Any,
    config: dict[str, Any],
    sigma: float = 0.08,
    val_times: list[float] | None = None,
) -> list[ValidationResult]:
    """Запустить 2D симуляцию адвекции-диффузии и сравнить с аналитикой.

    Args:
        solver_class: Класс Solver2D.
        config:       Конфиг симуляции.
        sigma:        Ширина начального гауссиана.
        val_times:    Моменты времени для проверки.

    Returns:
        Список ValidationResult.
    """
    import copy
    cfg = copy.deepcopy(config)

    cfg["reaction"]["decay_rate"] = 0.0
    cfg["reaction"]["source"]["enabled"] = False

    dom = cfg["domain"]
    cx = (dom["x_min"] + dom["x_max"]) / 2.0
    cy = (dom["y_min"] + dom["y_max"]) / 2.0

    cfg["initial_condition"] = {
        "type": "gaussian",
        "x0": cx, "y0": cy, "amplitude": 1.0,
        "sigma_x": sigma, "sigma_y": sigma,
    }

    D  = float(cfg["diffusion"]["Dx"])
    vx = float(cfg["velocity"]["vx"])
    vy = float(cfg["velocity"]["vy"])
    dx = (dom["x_max"] - dom["x_min"]) / (cfg["grid"]["nx"] - 1)
    dy = (dom["y_max"] - dom["y_min"]) / (cfg["grid"]["ny"] - 1)

    solver = solver_class(cfg)
    C_final, times, snapshots = solver.run()

    if val_times is None:
        val_times = [times[-1]]

    results: list[ValidationResult] = []
    for t_val in val_times:
        idx = int(np.argmin(np.abs(np.array(times) - t_val)))
        C_num = snapshots[idx]
        t_act = times[idx]

        C_ana = gaussian_advdiff_2d(
            solver.X, solver.Y, t_act, cx, cy, 1.0, sigma, D, vx, vy
        )
        results.append(compute_errors(C_num, C_ana, t_act, dx, dy))

    return results
