"""Контроль устойчивости: проверка CFL и адаптивный шаг по времени.

Критерии устойчивости
---------------------
Для схемы ADI (направление implicit):
    - Диффузионная часть безусловно устойчива (Crank-Nicolson).
    - Адвекционная (upwind) часть требует:
        CFL = dt * (|vx|/dx + |vy|/dy [+ |vz|/dz]) <= CFL_max (обычно 1.0)

Консервативно используем cfl_target < 1 (по умолчанию 0.4) для запаса.
"""

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

# Максимально допустимое значение CFL (теоретическое)
_CFL_MAX: float = 1.0


@dataclass
class StabilityInfo:
    """Результат проверки устойчивости для одного шага по времени."""
    cfl: float          # Текущее число CFL
    is_stable: bool     # True, если CFL <= cfl_max
    dt_used: float      # Фактически использованный шаг dt
    dt_suggested: float # Рекомендуемый dt для следующего шага


def check_and_adapt_2d(
    dt: float,
    dx: float,
    dy: float,
    vx: float,
    vy: float,
    config: dict[str, Any],
) -> StabilityInfo:
    """Проверить CFL и при необходимости уменьшить шаг dt для 2D задачи.

    Args:
        dt:     Предлагаемый шаг по времени.
        dx:     Шаг сетки по x.
        dy:     Шаг сетки по y.
        vx:     Скорость по x (максимальное значение по полю).
        vy:     Скорость по y (максимальное значение по полю).
        config: Словарь конфигурации симуляции.

    Returns:
        StabilityInfo с числом CFL и итоговым dt.
    """
    cfl_target: float = float(config["time"].get("cfl_target", 0.4))
    adaptive:   bool  = bool(config["time"].get("adaptive_dt", True))

    cfl = _compute_cfl_2d(dt, dx, dy, abs(vx), abs(vy))

    if cfl <= _CFL_MAX:
        is_stable = True
    else:
        is_stable = False
        if not adaptive:
            logger.warning(
                "CFL=%.4f > %.1f — неустойчиво! Включите adaptive_dt=true в конфиге.",
                cfl, _CFL_MAX,
            )

    # Рекомендуемый dt для следующего шага
    speed_sum = abs(vx) / dx + abs(vy) / dy
    dt_suggested = (cfl_target / speed_sum) if speed_sum > 0.0 else dt

    # Адаптируем если надо
    dt_used = min(dt, dt_suggested) if adaptive and not is_stable else dt

    if dt_used < dt:
        logger.info("dt адаптирован: %.2e → %.2e (CFL=%.3f)", dt, dt_used, cfl)

    return StabilityInfo(
        cfl=cfl,
        is_stable=is_stable,
        dt_used=dt_used,
        dt_suggested=dt_suggested,
    )


def check_and_adapt_3d(
    dt: float,
    dx: float,
    dy: float,
    dz: float,
    vx: float,
    vy: float,
    vz: float,
    config: dict[str, Any],
) -> StabilityInfo:
    """Проверить CFL и при необходимости уменьшить шаг dt для 3D задачи.

    Args:
        dt:       Предлагаемый шаг по времени.
        dx, dy, dz: Шаги сетки по каждому направлению.
        vx, vy, vz: Максимальные скорости по каждому направлению.
        config:   Словарь конфигурации симуляции.

    Returns:
        StabilityInfo с числом CFL и итоговым dt.
    """
    cfl_target: float = float(config["time"].get("cfl_target", 0.4))
    adaptive:   bool  = bool(config["time"].get("adaptive_dt", True))

    cfl = _compute_cfl_3d(dt, dx, dy, dz, abs(vx), abs(vy), abs(vz))

    is_stable = cfl <= _CFL_MAX
    if not is_stable and not adaptive:
        logger.warning(
            "CFL=%.4f > %.1f — неустойчиво! Включите adaptive_dt=true.",
            cfl, _CFL_MAX,
        )

    speed_sum = abs(vx) / dx + abs(vy) / dy + abs(vz) / dz
    dt_suggested = (cfl_target / speed_sum) if speed_sum > 0.0 else dt
    dt_used = min(dt, dt_suggested) if adaptive and not is_stable else dt

    if dt_used < dt:
        logger.info("3D dt адаптирован: %.2e → %.2e (CFL=%.3f)", dt, dt_used, cfl)

    return StabilityInfo(
        cfl=cfl,
        is_stable=is_stable,
        dt_used=dt_used,
        dt_suggested=dt_suggested,
    )


def diffusion_numbers_2d(
    dt: float, dx: float, dy: float, Dx: float, Dy: float
) -> tuple[float, float]:
    """Вернуть диффузионные числа rx, ry = Dk*dt/dk².

    Для ADI (Crank-Nicolson) схема безусловно устойчива по диффузии,
    но большие r могут снижать точность.

    Returns:
        (rx, ry)
    """
    return Dx * dt / dx ** 2, Dy * dt / dy ** 2


def diffusion_numbers_3d(
    dt: float,
    dx: float, dy: float, dz: float,
    Dx: float, Dy: float, Dz: float,
) -> tuple[float, float, float]:
    """Вернуть диффузионные числа rx, ry, rz для 3D.

    Returns:
        (rx, ry, rz)
    """
    return (
        Dx * dt / dx ** 2,
        Dy * dt / dy ** 2,
        Dz * dt / dz ** 2,
    )


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------

def _compute_cfl_2d(
    dt: float, dx: float, dy: float, avx: float, avy: float
) -> float:
    """CFL = dt * (|vx|/dx + |vy|/dy)."""
    return dt * (avx / dx + avy / dy)


def _compute_cfl_3d(
    dt: float,
    dx: float, dy: float, dz: float,
    avx: float, avy: float, avz: float,
) -> float:
    """CFL = dt * (|vx|/dx + |vy|/dy + |vz|/dz)."""
    return dt * (avx / dx + avy / dy + avz / dz)
