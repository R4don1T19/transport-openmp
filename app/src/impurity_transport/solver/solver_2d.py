"""2D солвер уравнения адвекции-диффузии-реакции.

Схема: ADI Peaceman-Rachford (Alternating Direction Implicit)
-----------------------------------------------------------------
Уравнение:
    ∂C/∂t + u·∂C/∂x + v·∂C/∂y = Dx·∂²C/∂x² + Dy·∂²C/∂y² - λC + S(x,y,t)

Расщепление операторов:
    Lx(C) = -u·∂C/∂x + Dx·∂²C/∂x²    (x-оператор)
    Ly(C) = -v·∂C/∂y + Dy·∂²C/∂y²    (y-оператор)
    R(C)  = -λC + S(x,y,t)             (реакция + источник)

Два полушага за один шаг dt:
    Полушаг 1 (x — неявный, y — явный):
        (I - dt/2·Lx) C* = (I + dt/2·Ly) Cⁿ + dt/2·R(Cⁿ)

    Полушаг 2 (y — неявный, x — явный):
        (I - dt/2·Ly) C^{n+1} = (I + dt/2·Lx) C* + dt/2·R(C*)

Граничные условия: Дирихле на всех границах.
Адвекция: схема против потока (upwind), 1-й порядок.
Трёхдиагональные системы: scipy.linalg.solve_banded.
"""

import logging
from typing import Any

import numpy as np
from scipy.linalg import solve_banded

from impurity_transport.solver.boundary import apply_bc_2d
from impurity_transport.solver.reaction import compute_reaction_2d
from impurity_transport.solver.stability import (
    StabilityInfo,
    check_and_adapt_2d,
    diffusion_numbers_2d,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Публичный класс солвера
# ---------------------------------------------------------------------------

class Solver2D:
    """Солвер уравнения адвекции-диффузии-реакции в 2D (схема ADI).

    Пример использования::

        from impurity_transport.io.config import load_config
        from impurity_transport.solver.solver_2d import Solver2D

        cfg = load_config("configs/default_2d.json")
        solver = Solver2D(cfg)
        solver.run()
    """

    def __init__(self, config: dict[str, Any]) -> None:
        """Инициализация солвера по конфигу.

        Args:
            config: Валидированный словарь конфигурации (из config.py).
        """
        self.config = config
        self._setup_grid()
        self._setup_velocity()
        self._setup_initial_condition()
        logger.info(
            "Solver2D инициализирован: сетка %dx%d, t=[%.3f, %.3f], dt=%.4e",
            self.nx, self.ny,
            self.t_start, self.t_end, self.dt,
        )

    # ------------------------------------------------------------------
    # Основной цикл
    # ------------------------------------------------------------------

    def run(self) -> tuple[np.ndarray, list[float], list[np.ndarray]]:
        """Запустить симуляцию.

        Returns:
            Кортеж (C_final, times, snapshots):
                C_final   — финальное поле концентрации (nx, ny).
                times     — список моментов времени снимков.
                snapshots — список полей C на каждом сохранённом шаге.
        """
        save_interval: int = int(self.config["output"].get("save_interval", 10))
        C = self.C.copy()
        t = self.t_start
        step = 0

        times: list[float] = [t]
        snapshots: list[np.ndarray] = [C.copy()]

        logger.info("Начало расчёта 2D. Всего шагов ~%d",
                    int((self.t_end - self.t_start) / self.dt))

        while t < self.t_end - 1e-12:
            dt_remaining = self.t_end - t
            dt_step = min(self.dt, dt_remaining)

            # Проверка и адаптация dt по числу CFL
            info: StabilityInfo = check_and_adapt_2d(
                dt_step,
                self.dx, self.dy,
                float(np.max(np.abs(self.Vx))),
                float(np.max(np.abs(self.Vy))),
                self.config,
            )
            dt_step = info.dt_used

            if step == 0:
                rx, ry = diffusion_numbers_2d(
                    dt_step, self.dx, self.dy,
                    self.config["diffusion"]["Dx"],
                    self.config["diffusion"]["Dy"],
                )
                logger.info("Диффузионные числа: rx=%.3f, ry=%.3f", rx, ry)

            C = self._adi_step(C, t, dt_step)
            t += dt_step
            step += 1

            if step % save_interval == 0:
                times.append(t)
                snapshots.append(C.copy())
                logger.debug("Шаг %d, t=%.4f, max(C)=%.4e", step, t, float(C.max()))

        # Финальный снимок
        if times[-1] < t - 1e-12:
            times.append(t)
            snapshots.append(C.copy())

        logger.info("Расчёт завершён. Всего шагов: %d, t_final=%.4f", step, t)
        self.C = C
        return C, times, snapshots

    # ------------------------------------------------------------------
    # ADI полный шаг
    # ------------------------------------------------------------------

    def _adi_step(self, C: np.ndarray, t: float, dt: float) -> np.ndarray:
        """Один шаг ADI Peaceman-Rachford.

        Args:
            C:  Поле концентрации (nx, ny).
            t:  Текущее время.
            dt: Шаг по времени.

        Returns:
            Обновлённое поле C^{n+1}.
        """
        dt2 = dt / 2.0
        bc  = self.config["boundary_conditions"]

        # Реакция в начале шага
        R_n = compute_reaction_2d(C, self.X, self.Y, t, self.config)

        # ---- Полушаг 1: x неявный, y явный --------------------------------
        # (I - dt2·Lx) C* = (I + dt2·Ly) Cⁿ + dt2·R_n
        rhs_1 = C + dt2 * self._apply_Ly_explicit(C) + dt2 * R_n
        C_star = self._solve_x_implicit(rhs_1, dt2)
        apply_bc_2d(C_star, bc)

        # Реакция в промежуточной точке
        R_star = compute_reaction_2d(C_star, self.X, self.Y, t + dt2, self.config)

        # ---- Полушаг 2: y неявный, x явный --------------------------------
        # (I - dt2·Ly) C^{n+1} = (I + dt2·Lx) C* + dt2·R_star
        rhs_2 = C_star + dt2 * self._apply_Lx_explicit(C_star) + dt2 * R_star
        C_new = self._solve_y_implicit(rhs_2, dt2)
        apply_bc_2d(C_new, bc)

        return C_new

    # ------------------------------------------------------------------
    # Явные операторы (для правой части)
    # ------------------------------------------------------------------

    def _apply_Lx_explicit(self, C: np.ndarray) -> np.ndarray:
        """Явно применить оператор Lx = -u·∂/∂x + Dx·∂²/∂x² к C."""
        dx, Dx = self.dx, self.config["diffusion"]["Dx"]
        out = np.zeros_like(C)

        # Внутренние узлы по x: i=1..nx-2, все j
        Cm = C[:-2, :]   # C[i-1, j]
        Cc = C[1:-1, :]  # C[i,   j]
        Cp = C[2:, :]    # C[i+1, j]

        Vx = self.Vx[1:-1, :]

        # Upwind адвекция по x
        adv = np.where(
            Vx >= 0,
            -Vx * (Cc - Cm) / dx,
            -Vx * (Cp - Cc) / dx,
        )
        diff = Dx * (Cm - 2.0 * Cc + Cp) / dx ** 2
        out[1:-1, :] = adv + diff
        return out

    def _apply_Ly_explicit(self, C: np.ndarray) -> np.ndarray:
        """Явно применить оператор Ly = -v·∂/∂y + Dy·∂²/∂y² к C."""
        dy, Dy = self.dy, self.config["diffusion"]["Dy"]
        out = np.zeros_like(C)

        Cm = C[:, :-2]   # C[i, j-1]
        Cc = C[:, 1:-1]  # C[i, j  ]
        Cp = C[:, 2:]    # C[i, j+1]

        Vy = self.Vy[:, 1:-1]

        adv = np.where(
            Vy >= 0,
            -Vy * (Cc - Cm) / dy,
            -Vy * (Cp - Cc) / dy,
        )
        diff = Dy * (Cm - 2.0 * Cc + Cp) / dy ** 2
        out[:, 1:-1] = adv + diff
        return out

    # ------------------------------------------------------------------
    # Неявные решатели трёхдиагональных систем
    # ------------------------------------------------------------------

    def _solve_x_implicit(self, rhs: np.ndarray, dt2: float) -> np.ndarray:
        """Решить (I - dt2·Lx) C* = rhs по строкам (для каждого j).

        Система трёхдиагональная вдоль x для фиксированного j.
        """
        dx, Dx = self.dx, self.config["diffusion"]["Dx"]
        nx = self.nx
        result = np.empty_like(rhs)

        for j in range(self.ny):
            vx_col = self.Vx[:, j]  # (nx,)
            ab, rhs_j = _build_tridiag_x(
                vx_col, dx, Dx, dt2, rhs[:, j],
                self.config["boundary_conditions"],
            )
            result[:, j] = solve_banded((1, 1), ab, rhs_j)

        return result

    def _solve_y_implicit(self, rhs: np.ndarray, dt2: float) -> np.ndarray:
        """Решить (I - dt2·Ly) C^{n+1} = rhs по столбцам (для каждого i)."""
        dy, Dy = self.dy, self.config["diffusion"]["Dy"]
        result = np.empty_like(rhs)

        for i in range(self.nx):
            vy_row = self.Vy[i, :]  # (ny,)
            ab, rhs_i = _build_tridiag_y(
                vy_row, dy, Dy, dt2, rhs[i, :],
                self.config["boundary_conditions"],
            )
            result[i, :] = solve_banded((1, 1), ab, rhs_i)

        return result

    # ------------------------------------------------------------------
    # Инициализация
    # ------------------------------------------------------------------

    def _setup_grid(self) -> None:
        """Построить координатные сетки."""
        dom  = self.config["domain"]
        grid = self.config["grid"]

        self.nx: int = int(grid["nx"])
        self.ny: int = int(grid["ny"])

        x = np.linspace(float(dom["x_min"]), float(dom["x_max"]), self.nx)
        y = np.linspace(float(dom["y_min"]), float(dom["y_max"]), self.ny)

        self.dx: float = x[1] - x[0]
        self.dy: float = y[1] - y[0]
        self.x: np.ndarray = x
        self.y: np.ndarray = y
        self.X, self.Y = np.meshgrid(x, y, indexing="ij")  # (nx, ny)

        time_cfg     = self.config["time"]
        self.t_start: float = float(time_cfg["t_start"])
        self.t_end:   float = float(time_cfg["t_end"])
        self.dt:      float = float(time_cfg["dt"])

    def _setup_velocity(self) -> None:
        """Построить поле скорости согласно конфигу."""
        vel_cfg = self.config["velocity"]
        vtype   = vel_cfg["type"]

        vx0 = float(vel_cfg["vx"])
        vy0 = float(vel_cfg["vy"])

        if vtype == "uniform":
            self.Vx = np.full((self.nx, self.ny), vx0)
            self.Vy = np.full((self.nx, self.ny), vy0)

        elif vtype == "poiseuille":
            # Параболический профиль Пуазейля вдоль y:
            # vx(y) = vx_max * 4*(y-y_min)*(y_max-y)/(y_max-y_min)²
            dom  = self.config["domain"]
            L    = float(dom["y_max"]) - float(dom["y_min"])
            y0   = float(dom["y_min"])
            poiseuille = vx0 * 4.0 * (self.Y - y0) * (y0 + L - self.Y) / L ** 2
            self.Vx = poiseuille
            self.Vy = np.zeros((self.nx, self.ny))
            logger.info("Профиль Пуазейля: vx_max=%.3f", vx0)

        else:
            raise ValueError(f"Неизвестный тип скорости: '{vtype}'")

    def _setup_initial_condition(self) -> None:
        """Построить начальное условие C(x,y,t=0)."""
        ic_cfg = self.config["initial_condition"]
        ic_type = ic_cfg.get("type", "gaussian")

        if ic_type == "gaussian":
            x0      = float(ic_cfg["x0"])
            y0      = float(ic_cfg["y0"])
            amp     = float(ic_cfg.get("amplitude", 1.0))
            sigma_x = float(ic_cfg.get("sigma_x", 0.05))
            sigma_y = float(ic_cfg.get("sigma_y", 0.05))
            self.C = amp * np.exp(
                -((self.X - x0) ** 2 / (2.0 * sigma_x ** 2))
                -((self.Y - y0) ** 2 / (2.0 * sigma_y ** 2))
            )

        elif ic_type == "uniform":
            amp    = float(ic_cfg.get("amplitude", 0.0))
            self.C = np.full((self.nx, self.ny), amp)

        elif ic_type == "zero":
            self.C = np.zeros((self.nx, self.ny))

        elif ic_type == "step":
            # Ступенька: C=amplitude левее x0, иначе 0
            x0  = float(ic_cfg["x0"])
            amp = float(ic_cfg.get("amplitude", 1.0))
            self.C = np.where(self.X <= x0, amp, 0.0)

        else:
            raise ValueError(f"Неизвестный тип начального условия: '{ic_type}'")

        # Применить граничные условия к начальному полю
        apply_bc_2d(self.C, self.config["boundary_conditions"])
        logger.info("Начальное условие '%s': max(C0)=%.4f", ic_type, float(self.C.max()))


# ---------------------------------------------------------------------------
# Вспомогательные функции сборки трёхдиагональных матриц
# ---------------------------------------------------------------------------

def _build_tridiag_x(
    vx: np.ndarray,
    dx: float,
    Dx: float,
    dt2: float,
    rhs: np.ndarray,
    bc: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Собрать полосчатую матрицу (I - dt2·Lx) для одного j-слоя.

    Формат solve_banded: ab[0] = верхняя диагональ (сдвинута),
                          ab[1] = главная диагональ,
                          ab[2] = нижняя диагональ (сдвинута).

    Args:
        vx:  Скорость vx по узлам x (nx,).
        dx:  Шаг сетки по x.
        Dx:  Коэффициент диффузии по x.
        dt2: Полушаг dt/2.
        rhs: Правая часть (nx,).
        bc:  Граничные условия из конфига.

    Returns:
        (ab, rhs_mod) — полосчатая матрица и изменённая правая часть.
    """
    n = len(vx)
    ab  = np.zeros((3, n))
    rhs = rhs.copy()

    r_diff = Dx / dx ** 2

    for i in range(1, n - 1):
        u = vx[i]
        # Upwind коэффициенты адвекции
        adv_lo = max(u, 0.0) / dx   # множитель C[i-1]
        adv_hi = max(-u, 0.0) / dx  # множитель C[i+1]

        lo = -(dt2 * (adv_lo + r_diff))          # нижняя диагональ
        di = 1.0 + dt2 * (adv_lo + adv_hi + 2.0 * r_diff)  # главная
        hi = -(dt2 * (adv_hi + r_diff))          # верхняя диагональ

        ab[2, i - 1] = lo   # нижняя (для i) хранится в ab[2, i-1]
        ab[1, i]     = di
        ab[0, i + 1] = hi   # верхняя (для i) хранится в ab[0, i+1]

    # Граничные условия (первая и последняя строки)
    bc_type = bc.get("type", "dirichlet")
    if bc_type == "neumann":
        # ∂C/∂x = 0: C[0] = C[1], C[-1] = C[-2]
        ab[1, 0]  = 1.0;  ab[0, 1]  = -1.0;  rhs[0]  = 0.0
        ab[1, -1] = 1.0;  ab[2, -2] = -1.0;  rhs[-1] = 0.0
    else:  # dirichlet
        ab[1, 0]  = 1.0;  ab[0, 1]  = 0.0
        ab[1, -1] = 1.0;  ab[2, -2] = 0.0
        rhs[0]  = float(bc["left"])
        rhs[-1] = float(bc["right"])

    return ab, rhs


def _build_tridiag_y(
    vy: np.ndarray,
    dy: float,
    Dy: float,
    dt2: float,
    rhs: np.ndarray,
    bc: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Собрать полосчатую матрицу (I - dt2·Ly) для одного i-слоя.

    Args:
        vy:  Скорость vy по узлам y (ny,).
        dy:  Шаг сетки по y.
        Dy:  Коэффициент диффузии по y.
        dt2: Полушаг dt/2.
        rhs: Правая часть (ny,).
        bc:  Граничные условия из конфига.

    Returns:
        (ab, rhs_mod) — полосчатая матрица и изменённая правая часть.
    """
    n = len(vy)
    ab  = np.zeros((3, n))
    rhs = rhs.copy()

    r_diff = Dy / dy ** 2

    for j in range(1, n - 1):
        v = vy[j]
        adv_lo = max(v, 0.0) / dy
        adv_hi = max(-v, 0.0) / dy

        lo = -(dt2 * (adv_lo + r_diff))
        di = 1.0 + dt2 * (adv_lo + adv_hi + 2.0 * r_diff)
        hi = -(dt2 * (adv_hi + r_diff))

        ab[2, j - 1] = lo
        ab[1, j]     = di
        ab[0, j + 1] = hi

    bc_type = bc.get("type", "dirichlet")
    if bc_type == "neumann":
        # ∂C/∂y = 0: C[0] = C[1], C[-1] = C[-2]
        ab[1, 0]  = 1.0;  ab[0, 1]  = -1.0;  rhs[0]  = 0.0
        ab[1, -1] = 1.0;  ab[2, -2] = -1.0;  rhs[-1] = 0.0
    else:  # dirichlet
        ab[1, 0]  = 1.0;  ab[0, 1]  = 0.0
        ab[1, -1] = 1.0;  ab[2, -2] = 0.0
        rhs[0]  = float(bc["bottom"])
        rhs[-1] = float(bc["top"])

    return ab, rhs
