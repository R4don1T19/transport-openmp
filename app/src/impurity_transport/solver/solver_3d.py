"""3D солвер уравнения адвекции-диффузии-реакции.

Схема: ADI Douglas-Rachford (расширение ADI на 3D)
-----------------------------------------------------------
Уравнение:
    ∂C/∂t + u·∂C/∂x + v·∂C/∂y + w·∂C/∂z
        = Dx·∂²C/∂x² + Dy·∂²C/∂y² + Dz·∂²C/∂z² - λC + S(x,y,z,t)

Операторное расщепление (Douglas, 1962):
    A = Lx = -u·∂/∂x + Dx·∂²/∂x²
    B = Ly = -v·∂/∂y + Dy·∂²/∂y²
    C_op = Lz = -w·∂/∂z + Dz·∂²/∂z²
    R = -λC + S

Три стадии за один шаг dt:

    Стадия 1 (x неявный):
        (I - dt/2·A) C¹ = (I + dt/2·A)Cⁿ + dt·B·Cⁿ + dt·C_op·Cⁿ + dt·R(Cⁿ)

    Стадия 2 (y неявный):
        (I - dt/2·B) C² = C¹ - dt/2·B·Cⁿ

    Стадия 3 (z неявный):
        (I - dt/2·C_op) C^{n+1} = C² - dt/2·C_op·Cⁿ

Трёхдиагональные системы решаются пакетным алгоритмом Томаса (numpy).
Граничные условия: Дирихле, применяются после каждой стадии.
"""

import logging
from typing import Any

import numpy as np

from impurity_transport.solver.boundary import apply_bc_3d
from impurity_transport.solver.reaction import compute_reaction_3d
from impurity_transport.solver.stability import (
    StabilityInfo,
    check_and_adapt_3d,
    diffusion_numbers_3d,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Публичный класс солвера
# ---------------------------------------------------------------------------

class Solver3D:
    """Солвер уравнения адвекции-диффузии-реакции в 3D (схема ADI Douglas-Rachford).

    Пример использования::

        from impurity_transport.io.config import load_config
        from impurity_transport.solver.solver_3d import Solver3D

        cfg = load_config("configs/default_3d.json")
        solver = Solver3D(cfg)
        C_final, times, snapshots = solver.run()
    """

    def __init__(self, config: dict[str, Any]) -> None:
        """Инициализация солвера по конфигу.

        Args:
            config: Валидированный словарь конфигурации.
        """
        self.config = config
        self._setup_grid()
        self._setup_velocity()
        self._setup_initial_condition()
        logger.info(
            "Solver3D инициализирован: сетка %dx%dx%d, t=[%.3f, %.3f], dt=%.4e",
            self.nx, self.ny, self.nz,
            self.t_start, self.t_end, self.dt,
        )

    # ------------------------------------------------------------------
    # Основной цикл
    # ------------------------------------------------------------------

    def run(self) -> tuple[np.ndarray, list[float], list[np.ndarray]]:
        """Запустить симуляцию.

        Returns:
            Кортеж (C_final, times, snapshots):
                C_final   — финальное поле концентрации (nx, ny, nz).
                times     — список моментов времени снимков.
                snapshots — список полей C на каждом сохранённом шаге.
        """
        save_interval: int = int(self.config["output"].get("save_interval", 10))
        C = self.C.copy()
        t = self.t_start
        step = 0

        times: list[float] = [t]
        snapshots: list[np.ndarray] = [C.copy()]

        n_steps_est = int((self.t_end - self.t_start) / self.dt)
        logger.info("Начало расчёта 3D. Всего шагов ~%d", n_steps_est)

        while t < self.t_end - 1e-12:
            dt_remaining = self.t_end - t
            dt_step = min(self.dt, dt_remaining)

            info: StabilityInfo = check_and_adapt_3d(
                dt_step,
                self.dx, self.dy, self.dz,
                float(np.max(np.abs(self.Vx))),
                float(np.max(np.abs(self.Vy))),
                float(np.max(np.abs(self.Vz))),
                self.config,
            )
            dt_step = info.dt_used

            if step == 0:
                rx, ry, rz = diffusion_numbers_3d(
                    dt_step,
                    self.dx, self.dy, self.dz,
                    self.config["diffusion"]["Dx"],
                    self.config["diffusion"]["Dy"],
                    self.config["diffusion"]["Dz"],
                )
                logger.info(
                    "Диффузионные числа: rx=%.3f, ry=%.3f, rz=%.3f", rx, ry, rz
                )

            C = self._adi_step(C, t, dt_step)
            t += dt_step
            step += 1

            if step % save_interval == 0:
                times.append(t)
                snapshots.append(C.copy())
                logger.debug(
                    "Шаг %d, t=%.4f, max(C)=%.4e", step, t, float(C.max())
                )

        if times[-1] < t - 1e-12:
            times.append(t)
            snapshots.append(C.copy())

        logger.info("Расчёт 3D завершён. Шагов: %d, t_final=%.4f", step, t)
        self.C = C
        return C, times, snapshots

    # ------------------------------------------------------------------
    # ADI Douglas-Rachford: три стадии
    # ------------------------------------------------------------------

    def _adi_step(self, C: np.ndarray, t: float, dt: float) -> np.ndarray:
        """Один полный шаг ADI Douglas-Rachford.

        Args:
            C:  Поле концентрации (nx, ny, nz).
            t:  Текущее время.
            dt: Шаг по времени.

        Returns:
            C^{n+1} формы (nx, ny, nz).
        """
        dt2 = dt / 2.0
        bc = self.config["boundary_conditions"]

        # Явные операторы и реакция в начале шага
        Lx_n  = self._apply_L_explicit(C, axis=0)
        Ly_n  = self._apply_L_explicit(C, axis=1)
        Lz_n  = self._apply_L_explicit(C, axis=2)
        R_n   = compute_reaction_3d(C, self.X, self.Y, self.Z, t, self.config)

        # ── Стадия 1: x-неявный ──────────────────────────────────────────
        # (I - dt2·Lx) C¹ = (I + dt2·Lx)Cⁿ + dt·Ly·Cⁿ + dt·Lz·Cⁿ + dt·R_n
        rhs1 = C + dt2 * Lx_n + dt * Ly_n + dt * Lz_n + dt * R_n
        C1 = self._sweep(rhs1, axis=0, dt2=dt2)
        apply_bc_3d(C1, bc)

        # ── Стадия 2: y-неявный ──────────────────────────────────────────
        # (I - dt2·Ly) C² = C¹ - dt2·Ly·Cⁿ
        rhs2 = C1 - dt2 * Ly_n
        C2 = self._sweep(rhs2, axis=1, dt2=dt2)
        apply_bc_3d(C2, bc)

        # ── Стадия 3: z-неявный ──────────────────────────────────────────
        # (I - dt2·Lz) C^{n+1} = C² - dt2·Lz·Cⁿ
        rhs3 = C2 - dt2 * Lz_n
        C_new = self._sweep(rhs3, axis=2, dt2=dt2)
        apply_bc_3d(C_new, bc)

        return C_new

    # ------------------------------------------------------------------
    # Явный оператор L_d (для правой части)
    # ------------------------------------------------------------------

    def _apply_L_explicit(self, C: np.ndarray, axis: int) -> np.ndarray:
        """Явно применить одномерный дифференциальный оператор вдоль axis.

        L_d(C) = -v_d · (upwind) + D_d · (∂²C/∂d²)

        Args:
            C:    Поле концентрации (nx, ny, nz).
            axis: 0 → x, 1 → y, 2 → z.

        Returns:
            Массив L_d(C) той же формы.
        """
        out = np.zeros_like(C)
        cfg_diff = self.config["diffusion"]

        if axis == 0:
            V, D, h = self.Vx, float(cfg_diff["Dx"]), self.dx
            Cm, Cc, Cp = C[:-2, :, :], C[1:-1, :, :], C[2:, :, :]
            Vc = V[1:-1, :, :]
            adv = np.where(Vc >= 0,
                           -Vc * (Cc - Cm) / h,
                           -Vc * (Cp - Cc) / h)
            out[1:-1, :, :] = adv + D * (Cm - 2 * Cc + Cp) / h ** 2

        elif axis == 1:
            V, D, h = self.Vy, float(cfg_diff["Dy"]), self.dy
            Cm, Cc, Cp = C[:, :-2, :], C[:, 1:-1, :], C[:, 2:, :]
            Vc = V[:, 1:-1, :]
            adv = np.where(Vc >= 0,
                           -Vc * (Cc - Cm) / h,
                           -Vc * (Cp - Cc) / h)
            out[:, 1:-1, :] = adv + D * (Cm - 2 * Cc + Cp) / h ** 2

        elif axis == 2:
            V, D, h = self.Vz, float(cfg_diff["Dz"]), self.dz
            Cm, Cc, Cp = C[:, :, :-2], C[:, :, 1:-1], C[:, :, 2:]
            Vc = V[:, :, 1:-1]
            adv = np.where(Vc >= 0,
                           -Vc * (Cc - Cm) / h,
                           -Vc * (Cp - Cc) / h)
            out[:, :, 1:-1] = adv + D * (Cm - 2 * Cc + Cp) / h ** 2

        return out

    # ------------------------------------------------------------------
    # Неявный sweep: решение трёхдиагональных систем вдоль axis
    # ------------------------------------------------------------------

    def _sweep(self, rhs: np.ndarray, axis: int, dt2: float) -> np.ndarray:
        """Решить (I - dt2·L_d) * result = rhs пакетным алгоритмом Томаса.

        Массив переставляется так, чтобы ось sweep оказалась последней,
        затем производится пакетное решение для всех слоёв сразу.

        Args:
            rhs:  Правая часть (nx, ny, nz).
            axis: Направление неявного sweep (0, 1 или 2).
            dt2:  Полушаг dt/2.

        Returns:
            Решение той же формы, что rhs.
        """
        cfg_diff = self.config["diffusion"]
        bc = self.config["boundary_conditions"]

        bc_type = bc.get("type", "dirichlet")
        if axis == 0:
            V, D, h = self.Vx, float(cfg_diff["Dx"]), self.dx
            bc_lo = float(bc["x_min"]) if bc_type == "dirichlet" else 0.0
            bc_hi = float(bc["x_max"]) if bc_type == "dirichlet" else 0.0
        elif axis == 1:
            V, D, h = self.Vy, float(cfg_diff["Dy"]), self.dy
            bc_lo = float(bc["y_min"]) if bc_type == "dirichlet" else 0.0
            bc_hi = float(bc["y_max"]) if bc_type == "dirichlet" else 0.0
        else:
            V, D, h = self.Vz, float(cfg_diff["Dz"]), self.dz
            bc_lo = float(bc["z_min"]) if bc_type == "dirichlet" else 0.0
            bc_hi = float(bc["z_max"]) if bc_type == "dirichlet" else 0.0

        # Переставляем оси: sweep-направление → ось 0 → затем flatten остальных
        # Итоговая форма для пакетного решения: (n_sweep, batch)
        axes_order = [axis] + [i for i in range(3) if i != axis]
        V_t   = V.transpose(axes_order)       # (n, ...)
        rhs_t = rhs.transpose(axes_order)     # (n, ...)

        n      = V_t.shape[0]
        batch  = V_t.shape[1] * V_t.shape[2]

        V_2d   = V_t.reshape(n, batch)        # (n, batch)
        rhs_2d = rhs_t.reshape(n, batch)      # (n, batch)

        # Коэффициенты трёхдиагональной матрицы (I - dt2·L_d)
        r_diff = D / h ** 2

        adv_lo = np.maximum(V_2d, 0.0) / h    # upwind: C[i-1]
        adv_hi = np.maximum(-V_2d, 0.0) / h   # upwind: C[i+1]

        # lower[i] = sub-diagonal = -(dt2*(adv_lo + r_diff))
        lower = -(dt2 * (adv_lo + r_diff))    # (n, batch)
        # diag[i]  = 1 + dt2*(adv_lo + adv_hi + 2*r_diff)
        diag  = 1.0 + dt2 * (adv_lo + adv_hi + 2.0 * r_diff)
        # upper[i] = super-diagonal = -(dt2*(adv_hi + r_diff))
        upper = -(dt2 * (adv_hi + r_diff))    # (n, batch)

        # Граничные строки
        if bc_type == "neumann":
            # ∂C/∂n = 0: C[0] = C[1], C[-1] = C[-2]
            diag[0, :]   = 1.0;  upper[0, :]  = -1.0;  lower[0, :]  = 0.0
            rhs_2d[0, :] = 0.0
            diag[-1, :]  = 1.0;  lower[-1, :] = -1.0;  upper[-1, :] = 0.0
            rhs_2d[-1, :] = 0.0
        else:  # dirichlet
            diag[0, :]  = 1.0;  upper[0, :]  = 0.0
            diag[-1, :] = 1.0;  lower[-1, :] = 0.0
            rhs_2d[0, :]  = bc_lo
            rhs_2d[-1, :] = bc_hi

        # Пакетный алгоритм Томаса: оси (n, batch) → (n, batch)
        sol_2d = _thomas_batch(lower, diag, upper, rhs_2d)

        # Восстанавливаем исходную форму (nx, ny, nz)
        sol_t  = sol_2d.reshape(V_t.shape)
        inv_order = np.argsort(axes_order)
        result = sol_t.transpose(inv_order)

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
        self.nz: int = int(grid["nz"])

        x = np.linspace(float(dom["x_min"]), float(dom["x_max"]), self.nx)
        y = np.linspace(float(dom["y_min"]), float(dom["y_max"]), self.ny)
        z = np.linspace(float(dom["z_min"]), float(dom["z_max"]), self.nz)

        self.dx: float = x[1] - x[0]
        self.dy: float = y[1] - y[0]
        self.dz: float = z[1] - z[0]
        self.x, self.y, self.z = x, y, z

        self.X, self.Y, self.Z = np.meshgrid(x, y, z, indexing="ij")  # (nx,ny,nz)

        time_cfg      = self.config["time"]
        self.t_start: float = float(time_cfg["t_start"])
        self.t_end:   float = float(time_cfg["t_end"])
        self.dt:      float = float(time_cfg["dt"])

    def _setup_velocity(self) -> None:
        """Построить поле скорости согласно конфигу."""
        vel_cfg = self.config["velocity"]
        vtype   = vel_cfg["type"]

        vx0 = float(vel_cfg["vx"])
        vy0 = float(vel_cfg["vy"])
        vz0 = float(vel_cfg["vz"])

        if vtype == "uniform":
            self.Vx = np.full((self.nx, self.ny, self.nz), vx0)
            self.Vy = np.full((self.nx, self.ny, self.nz), vy0)
            self.Vz = np.full((self.nx, self.ny, self.nz), vz0)

        elif vtype == "poiseuille":
            # Параболический профиль в yz-плоскости:
            # vx(y,z) = vx_max * 4*(y-y_min)*(y_max-y)/Ly² [упрощённо только по y]
            dom = self.config["domain"]
            Ly  = float(dom["y_max"]) - float(dom["y_min"])
            y0  = float(dom["y_min"])
            poiseuille = vx0 * 4.0 * (self.Y - y0) * (y0 + Ly - self.Y) / Ly ** 2
            self.Vx = poiseuille
            self.Vy = np.zeros((self.nx, self.ny, self.nz))
            self.Vz = np.zeros((self.nx, self.ny, self.nz))
            logger.info("3D профиль Пуазейля: vx_max=%.3f", vx0)

        else:
            raise ValueError(f"Неизвестный тип скорости: '{vtype}'")

    def _setup_initial_condition(self) -> None:
        """Построить начальное условие C(x,y,z,t=0)."""
        ic_cfg  = self.config["initial_condition"]
        ic_type = ic_cfg.get("type", "gaussian")

        if ic_type == "gaussian":
            x0      = float(ic_cfg["x0"])
            y0      = float(ic_cfg["y0"])
            z0      = float(ic_cfg["z0"])
            amp     = float(ic_cfg.get("amplitude", 1.0))
            sx      = float(ic_cfg.get("sigma_x", 0.05))
            sy      = float(ic_cfg.get("sigma_y", 0.05))
            sz      = float(ic_cfg.get("sigma_z", 0.05))
            self.C = amp * np.exp(
                -((self.X - x0) ** 2 / (2.0 * sx ** 2))
                -((self.Y - y0) ** 2 / (2.0 * sy ** 2))
                -((self.Z - z0) ** 2 / (2.0 * sz ** 2))
            )

        elif ic_type == "uniform":
            amp    = float(ic_cfg.get("amplitude", 0.0))
            self.C = np.full((self.nx, self.ny, self.nz), amp)

        elif ic_type == "zero":
            self.C = np.zeros((self.nx, self.ny, self.nz))

        elif ic_type == "step":
            x0  = float(ic_cfg["x0"])
            amp = float(ic_cfg.get("amplitude", 1.0))
            self.C = np.where(self.X <= x0, amp, 0.0)

        else:
            raise ValueError(f"Неизвестный тип начального условия: '{ic_type}'")

        apply_bc_3d(self.C, self.config["boundary_conditions"])
        logger.info(
            "3D начальное условие '%s': max(C0)=%.4f", ic_type, float(self.C.max())
        )


# ---------------------------------------------------------------------------
# Пакетный алгоритм Томаса (векторизованный)
# ---------------------------------------------------------------------------

def _thomas_batch(
    lower: np.ndarray,
    diag:  np.ndarray,
    upper: np.ndarray,
    rhs:   np.ndarray,
) -> np.ndarray:
    """Решить пакет трёхдиагональных систем алгоритмом Томаса.

    Все входные массивы имеют форму (n, batch), где:
        n     — размер системы (число узлов вдоль sweep-направления),
        batch — число одновременно решаемых систем.

    lower[0, :] и upper[-1, :] не используются (должны быть 0).

    Args:
        lower: Нижняя диагональ (n, batch).
        diag:  Главная диагональ (n, batch).
        upper: Верхняя диагональ (n, batch).
        rhs:   Правая часть (n, batch).

    Returns:
        Решение x формы (n, batch).
    """
    n, batch = rhs.shape

    c_prime = np.empty_like(rhs)
    d_prime = np.empty_like(rhs)

    # Прямой ход
    inv_b0         = 1.0 / diag[0, :]
    c_prime[0, :]  = upper[0, :] * inv_b0
    d_prime[0, :]  = rhs[0, :]   * inv_b0

    for i in range(1, n):
        w              = diag[i, :] - lower[i, :] * c_prime[i - 1, :]
        inv_w          = 1.0 / w
        c_prime[i, :] = upper[i, :] * inv_w
        d_prime[i, :] = (rhs[i, :] - lower[i, :] * d_prime[i - 1, :]) * inv_w

    # Обратный ход
    x = np.empty_like(rhs)
    x[-1, :] = d_prime[-1, :]
    for i in range(n - 2, -1, -1):
        x[i, :] = d_prime[i, :] - c_prime[i, :] * x[i + 1, :]

    return x
