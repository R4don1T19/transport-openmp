"""Тесты 3D ADI-солвера: физические свойства и численные проверки."""

import numpy as np
import pytest

from impurity_transport.solver.solver_3d import Solver3D, _thomas_batch


def _minimal_config_3d(
    nx=16, ny=16, nz=16,
    vx=0.0, vy=0.0, vz=0.0,
    Dx=0.01, Dy=0.01, Dz=0.01,
    decay=0.0, source_enabled=False,
    t_end=0.02, dt=0.005,
    ic_type="gaussian",
):
    """Минимальный конфиг для тестов 3D (маленькая сетка для скорости)."""
    return {
        "simulation": {"dimensions": 3},
        "domain": {
            "x_min": 0.0, "x_max": 1.0,
            "y_min": 0.0, "y_max": 1.0,
            "z_min": 0.0, "z_max": 1.0,
        },
        "grid": {"nx": nx, "ny": ny, "nz": nz},
        "time": {
            "t_start": 0.0, "t_end": t_end, "dt": dt,
            "adaptive_dt": True, "cfl_target": 0.4,
        },
        "velocity": {"type": "uniform", "vx": vx, "vy": vy, "vz": vz},
        "diffusion": {"Dx": Dx, "Dy": Dy, "Dz": Dz},
        "reaction": {
            "decay_rate": decay,
            "source": {
                "enabled": source_enabled,
                "type": "gaussian",
                "x0": 0.5, "y0": 0.5, "z0": 0.5,
                "amplitude": 1.0, "sigma": 0.05,
            },
        },
        "initial_condition": {
            "type": ic_type,
            "x0": 0.5, "y0": 0.5, "z0": 0.5,
            "amplitude": 1.0,
            "sigma_x": 0.05, "sigma_y": 0.05, "sigma_z": 0.05,
        },
        "boundary_conditions": {
            "type": "dirichlet",
            "x_min": 0.0, "x_max": 0.0,
            "y_min": 0.0, "y_max": 0.0,
            "z_min": 0.0, "z_max": 0.0,
        },
        "advection_scheme": "upwind",
        "output": {
            "output_dir": "data/output", "save_interval": 2,
            "save_csv": False, "save_plots": False, "plot_interval": 100,
        },
        "logging": {"level": "WARNING", "log_file": None},
    }


# ---------------------------------------------------------------------------
# Тесты алгоритма Томаса
# ---------------------------------------------------------------------------

class TestThomasBatch:
    def test_single_system_identity(self):
        """Единичная матрица: решение = правая часть."""
        n, batch = 5, 1
        lower = np.zeros((n, batch))
        diag  = np.ones((n, batch))
        upper = np.zeros((n, batch))
        rhs   = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
        x = _thomas_batch(lower, diag, upper, rhs)
        assert np.allclose(x, rhs)

    def test_batch_consistency(self):
        """Решение для каждой системы в пакете независимо."""
        n, batch = 6, 10
        lower = np.zeros((n, batch)); lower[1:, :] = -0.5
        diag  = np.ones((n, batch)) * 2.0
        upper = np.zeros((n, batch)); upper[:-1, :] = -0.5
        rhs   = np.random.RandomState(42).randn(n, batch)

        x = _thomas_batch(lower, diag, upper, rhs)

        # Проверка Ax = rhs для каждой системы
        for b in range(batch):
            Ax = np.zeros(n)
            Ax[0]  = diag[0, b] * x[0, b] + upper[0, b] * x[1, b]
            Ax[-1] = lower[-1, b] * x[-2, b] + diag[-1, b] * x[-1, b]
            for i in range(1, n - 1):
                Ax[i] = (lower[i, b] * x[i-1, b]
                         + diag[i, b]  * x[i, b]
                         + upper[i, b] * x[i+1, b])
            assert np.allclose(Ax, rhs[:, b], atol=1e-10)

    def test_dirichlet_bc_in_system(self):
        """Граничные строки (единичные): x[0]=rhs[0], x[-1]=rhs[-1]."""
        n, batch = 8, 4
        lower = np.full((n, batch), -0.3)
        diag  = np.ones((n, batch))
        upper = np.full((n, batch), -0.3)
        rhs   = np.ones((n, batch))

        # Имитация Дирихле: первая и последняя строки — единичные
        lower[0, :] = 0.0;  upper[0, :] = 0.0
        lower[-1, :] = 0.0; upper[-1, :] = 0.0
        rhs[0, :] = 2.0
        rhs[-1, :] = 5.0

        x = _thomas_batch(lower, diag, upper, rhs)
        assert np.allclose(x[0, :], 2.0)
        assert np.allclose(x[-1, :], 5.0)


# ---------------------------------------------------------------------------
# Тесты инициализации Solver3D
# ---------------------------------------------------------------------------

class TestSolver3DInit:
    def test_grid_shape(self):
        cfg = _minimal_config_3d(nx=8, ny=10, nz=12)
        solver = Solver3D(cfg)
        assert solver.C.shape == (8, 10, 12)

    def test_initial_max_gaussian(self):
        # В 3D Гауссиана срезается по трём осям: пик на грубой сетке (16³) < 1.0
        # Проверяем что пик положительный и заметно больше нуля
        cfg = _minimal_config_3d()
        solver = Solver3D(cfg)
        assert float(solver.C.max()) > 0.3

    def test_boundary_zero_after_init(self):
        cfg = _minimal_config_3d()
        solver = Solver3D(cfg)
        C = solver.C
        assert np.all(C[0, :, :]  == 0.0), "x_min не ноль"
        assert np.all(C[-1, :, :] == 0.0), "x_max не ноль"
        assert np.all(C[:, 0, :]  == 0.0), "y_min не ноль"
        assert np.all(C[:, -1, :] == 0.0), "y_max не ноль"
        assert np.all(C[:, :, 0]  == 0.0), "z_min не ноль"
        assert np.all(C[:, :, -1] == 0.0), "z_max не ноль"

    def test_velocity_shapes(self):
        cfg = _minimal_config_3d(nx=8, ny=8, nz=8)
        solver = Solver3D(cfg)
        assert solver.Vx.shape == (8, 8, 8)
        assert solver.Vy.shape == (8, 8, 8)
        assert solver.Vz.shape == (8, 8, 8)

    def test_poiseuille_velocity_profile(self):
        cfg = _minimal_config_3d(nx=8, ny=16, nz=8)
        cfg["velocity"] = {"type": "poiseuille", "vx": 1.0, "vy": 0.0, "vz": 0.0}
        solver = Solver3D(cfg)
        # Vx должен быть максимальным у центра по y
        ny = solver.ny
        assert float(solver.Vx[:, ny//2, :].mean()) > float(solver.Vx[:, 1, :].mean())
        assert np.allclose(solver.Vy, 0.0)
        assert np.allclose(solver.Vz, 0.0)


# ---------------------------------------------------------------------------
# Тесты физических свойств Solver3D
# ---------------------------------------------------------------------------

class TestSolver3DPhysics:
    def test_diffusion_spreads_peak(self):
        """При v=0 пятно расплывается — максимум убывает."""
        cfg = _minimal_config_3d(vx=0.0, vy=0.0, vz=0.0)
        solver = Solver3D(cfg)
        C_max_0 = float(solver.C.max())
        C_final, _, _ = solver.run()
        assert float(C_final.max()) < C_max_0

    def test_mass_decays_with_lambda(self):
        """При λ>0 без источника суммарная масса убывает."""
        cfg = _minimal_config_3d(decay=2.0, source_enabled=False)
        solver = Solver3D(cfg)
        C0_sum = solver.C.sum()
        C_final, _, _ = solver.run()
        assert C_final.sum() < C0_sum

    def test_dirichlet_bc_preserved_all_steps(self):
        """Нулевые граничные условия соблюдаются на всех снимках."""
        cfg = _minimal_config_3d(t_end=0.01, dt=0.005)
        solver = Solver3D(cfg)
        _, _, snapshots = solver.run()
        for snap in snapshots:
            assert np.allclose(snap[0, :, :],  0.0, atol=1e-12), "x_min нарушен"
            assert np.allclose(snap[-1, :, :], 0.0, atol=1e-12), "x_max нарушен"
            assert np.allclose(snap[:, 0, :],  0.0, atol=1e-12), "y_min нарушен"
            assert np.allclose(snap[:, -1, :], 0.0, atol=1e-12), "y_max нарушен"
            assert np.allclose(snap[:, :, 0],  0.0, atol=1e-12), "z_min нарушен"
            assert np.allclose(snap[:, :, -1], 0.0, atol=1e-12), "z_max нарушен"

    def test_concentration_non_negative(self):
        """Концентрация не должна быть сильно отрицательной."""
        cfg = _minimal_config_3d(vx=0.1, vy=0.0, vz=0.0)
        solver = Solver3D(cfg)
        C_final, _, _ = solver.run()
        assert float(C_final.min()) >= -1e-10

    def test_source_increases_total_mass(self):
        """Источник увеличивает суммарную концентрацию."""
        cfg_no  = _minimal_config_3d(decay=0.0, source_enabled=False)
        cfg_src = _minimal_config_3d(decay=0.0, source_enabled=True)

        sol_no  = Solver3D(cfg_no)
        sol_src = Solver3D(cfg_src)

        C_no,  _, _ = sol_no.run()
        C_src, _, _ = sol_src.run()
        assert C_src.sum() > C_no.sum()

    def test_output_snapshots_structure(self):
        """times и snapshots должны иметь одинаковую длину."""
        cfg = _minimal_config_3d()
        cfg["output"]["save_interval"] = 1
        solver = Solver3D(cfg)
        _, times, snapshots = solver.run()
        assert len(times) == len(snapshots)
        assert all(s.shape == (16, 16, 16) for s in snapshots)

    def test_zero_ic_stays_zero_no_source(self):
        """Нулевое начальное условие без источника → решение остаётся нулём."""
        cfg = _minimal_config_3d(ic_type="zero", source_enabled=False, decay=0.0)
        solver = Solver3D(cfg)
        C_final, _, _ = solver.run()
        assert np.allclose(C_final, 0.0, atol=1e-12)
