"""Тесты 2D ADI-солвера: физические свойства и численная сходимость."""

import numpy as np
import pytest

from impurity_transport.io.config import load_config
from impurity_transport.solver.solver_2d import Solver2D


def _minimal_config(
    nx=32, ny=32,
    vx=0.0, vy=0.0,
    Dx=0.01, Dy=0.01,
    decay=0.0, source_enabled=False,
    t_end=0.05, dt=0.005,
    ic_type="gaussian",
):
    """Создать минимальный конфиг для тестов."""
    return {
        "simulation": {"dimensions": 2},
        "domain": {"x_min": 0.0, "x_max": 1.0, "y_min": 0.0, "y_max": 1.0},
        "grid": {"nx": nx, "ny": ny},
        "time": {
            "t_start": 0.0, "t_end": t_end, "dt": dt,
            "adaptive_dt": True, "cfl_target": 0.4,
        },
        "velocity": {"type": "uniform", "vx": vx, "vy": vy},
        "diffusion": {"Dx": Dx, "Dy": Dy},
        "reaction": {
            "decay_rate": decay,
            "source": {
                "enabled": source_enabled,
                "type": "gaussian",
                "x0": 0.5, "y0": 0.5, "amplitude": 1.0, "sigma": 0.05,
            },
        },
        "initial_condition": {
            "type": ic_type, "x0": 0.5, "y0": 0.5,
            "amplitude": 1.0, "sigma_x": 0.05, "sigma_y": 0.05,
        },
        "boundary_conditions": {
            "type": "dirichlet",
            "left": 0.0, "right": 0.0, "bottom": 0.0, "top": 0.0,
        },
        "advection_scheme": "upwind",
        "output": {"output_dir": "data/output", "save_interval": 5,
                   "save_csv": False, "save_plots": False, "plot_interval": 100},
        "logging": {"level": "WARNING", "log_file": None},
    }


class TestSolver2DInit:
    def test_grid_shape(self):
        cfg = _minimal_config(nx=16, ny=24)
        solver = Solver2D(cfg)
        assert solver.C.shape == (16, 24)

    def test_initial_max_gaussian(self):
        cfg = _minimal_config()
        solver = Solver2D(cfg)
        # Максимум вблизи центра (0.5, 0.5)
        assert float(solver.C.max()) > 0.9

    def test_boundary_zero_after_init(self):
        cfg = _minimal_config()
        solver = Solver2D(cfg)
        assert np.all(solver.C[0, :]  == 0.0)
        assert np.all(solver.C[-1, :] == 0.0)
        assert np.all(solver.C[:, 0]  == 0.0)
        assert np.all(solver.C[:, -1] == 0.0)

    def test_poiseuille_velocity(self):
        cfg = _minimal_config()
        cfg["velocity"] = {"type": "poiseuille", "vx": 1.0, "vy": 0.0}
        solver = Solver2D(cfg)
        # Максимум скорости у центра y=0.5
        i_mid = solver.ny // 2
        assert float(solver.Vx[:, i_mid].mean()) > float(solver.Vx[:, 1].mean())


class TestSolver2DPhysics:
    def test_mass_decays_with_decay_rate(self):
        """При λ>0 и без источника масса должна убывать."""
        cfg = _minimal_config(decay=1.0, source_enabled=False, t_end=0.1)
        solver = Solver2D(cfg)
        C0_sum = solver.C.sum()
        C_final, _, _ = solver.run()
        assert C_final.sum() < C0_sum

    def test_zero_velocity_diffusion_spreads(self):
        """При v=0 пятно должно расшириться (max уменьшается)."""
        cfg = _minimal_config(vx=0.0, vy=0.0, t_end=0.05)
        solver = Solver2D(cfg)
        C_max_0 = float(solver.C.max())
        C_final, _, _ = solver.run()
        assert float(C_final.max()) < C_max_0

    def test_dirichlet_bc_preserved(self):
        """Граничные условия должны соблюдаться на каждом шаге."""
        cfg = _minimal_config(t_end=0.02)
        solver = Solver2D(cfg)
        C_final, _, snapshots = solver.run()
        for snap in snapshots:
            assert np.allclose(snap[0, :],  0.0, atol=1e-12)
            assert np.allclose(snap[-1, :], 0.0, atol=1e-12)
            assert np.allclose(snap[:, 0],  0.0, atol=1e-12)
            assert np.allclose(snap[:, -1], 0.0, atol=1e-12)

    def test_concentration_non_negative(self):
        """Концентрация не должна быть отрицательной (физическое ограничение)."""
        cfg = _minimal_config(vx=0.2, vy=0.0, t_end=0.05)
        solver = Solver2D(cfg)
        C_final, _, _ = solver.run()
        # Допускаем небольшие численные отрицательные значения
        assert float(C_final.min()) >= -1e-10

    def test_source_increases_mass(self):
        """Включённый источник должен увеличивать суммарную концентрацию."""
        cfg_no_src = _minimal_config(decay=0.0, source_enabled=False, t_end=0.02)
        cfg_src    = _minimal_config(decay=0.0, source_enabled=True,  t_end=0.02)

        solver_no  = Solver2D(cfg_no_src)
        solver_src = Solver2D(cfg_src)

        C_no,  _, _ = solver_no.run()
        C_src, _, _ = solver_src.run()

        assert C_src.sum() > C_no.sum()

    def test_snapshots_count(self):
        """Количество снимков должно соответствовать save_interval."""
        cfg = _minimal_config(t_end=0.05, dt=0.005)
        cfg["output"]["save_interval"] = 2
        solver = Solver2D(cfg)
        _, times, snapshots = solver.run()
        assert len(times) == len(snapshots)
        assert len(snapshots) >= 2
