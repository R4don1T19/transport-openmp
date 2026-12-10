"""Тесты аналитических решений и метрик ошибки."""

import numpy as np
import pytest

from impurity_transport.validation.analytical import (
    gaussian_diffusion_2d,
    gaussian_advdiff_2d,
    gaussian_diffusion_3d,
    compute_errors,
    validate_2d_diffusion,
    validate_2d_advdiff,
    ValidationResult,
)


def _make_grid_2d(n=32):
    x = np.linspace(0, 1, n)
    y = np.linspace(0, 1, n)
    return np.meshgrid(x, y, indexing="ij")


def _make_grid_3d(n=16):
    x = np.linspace(0, 1, n)
    y = np.linspace(0, 1, n)
    z = np.linspace(0, 1, n)
    return np.meshgrid(x, y, z, indexing="ij")


class TestGaussianDiffusion2D:
    def test_at_zero_time_equals_ic(self):
        X, Y = _make_grid_2d()
        C = gaussian_diffusion_2d(X, Y, 0.0, 0.5, 0.5, 1.0, 0.1, 0.01)
        C_ic = np.exp(-((X - 0.5)**2 + (Y - 0.5)**2) / (2 * 0.1**2))
        assert np.allclose(C, C_ic)

    def test_peak_decreases_over_time(self):
        X, Y = _make_grid_2d()
        C0 = gaussian_diffusion_2d(X, Y, 0.01, 0.5, 0.5, 1.0, 0.1, 0.01)
        C1 = gaussian_diffusion_2d(X, Y, 0.10, 0.5, 0.5, 1.0, 0.1, 0.01)
        assert C1.max() < C0.max()

    def test_peak_location_stays_at_center(self):
        X, Y = _make_grid_2d(64)
        C = gaussian_diffusion_2d(X, Y, 0.1, 0.5, 0.5, 1.0, 0.05, 0.01)
        i_max, j_max = np.unravel_index(np.argmax(C), C.shape)
        assert abs(X[i_max, j_max] - 0.5) < 0.02
        assert abs(Y[i_max, j_max] - 0.5) < 0.02

    def test_positive_everywhere(self):
        X, Y = _make_grid_2d()
        C = gaussian_diffusion_2d(X, Y, 0.05, 0.5, 0.5, 1.0, 0.1, 0.01)
        assert np.all(C > 0)


class TestGaussianAdvDiff2D:
    def test_peak_advected_correctly(self):
        X, Y = _make_grid_2d(64)
        vx, t = 0.2, 0.5
        C = gaussian_advdiff_2d(X, Y, t, 0.3, 0.5, 1.0, 0.05, 0.005, vx, 0.0)
        i_max, j_max = np.unravel_index(np.argmax(C), C.shape)
        # Ожидаемый центр: x0 + vx*t = 0.3 + 0.1 = 0.4
        assert abs(X[i_max, j_max] - 0.4) < 0.03

    def test_no_advection_equals_pure_diffusion(self):
        X, Y = _make_grid_2d()
        C_adv  = gaussian_advdiff_2d(X, Y, 0.1, 0.5, 0.5, 1.0, 0.1, 0.01, 0.0, 0.0)
        C_diff = gaussian_diffusion_2d(X, Y, 0.1, 0.5, 0.5, 1.0, 0.1, 0.01)
        assert np.allclose(C_adv, C_diff)


class TestGaussianDiffusion3D:
    def test_at_zero_time(self):
        X, Y, Z = _make_grid_3d()
        C = gaussian_diffusion_3d(X, Y, Z, 0.0, 0.5, 0.5, 0.5, 1.0, 0.1, 0.01)
        C_ic = np.exp(-((X-0.5)**2+(Y-0.5)**2+(Z-0.5)**2)/(2*0.1**2))
        assert np.allclose(C, C_ic)

    def test_peak_decreases(self):
        X, Y, Z = _make_grid_3d()
        C0 = gaussian_diffusion_3d(X, Y, Z, 0.01, 0.5, 0.5, 0.5, 1.0, 0.1, 0.01)
        C1 = gaussian_diffusion_3d(X, Y, Z, 0.10, 0.5, 0.5, 0.5, 1.0, 0.1, 0.01)
        assert C1.max() < C0.max()


class TestComputeErrors:
    def test_identical_fields_zero_error(self):
        X, Y = _make_grid_2d(20)
        C = gaussian_diffusion_2d(X, Y, 0.05, 0.5, 0.5, 1.0, 0.1, 0.01)
        dx = dy = 1.0 / 19
        r = compute_errors(C, C, 0.05, dx, dy)
        assert r.l2_error < 1e-14
        assert r.linf_error < 1e-14
        assert r.mass_error_pct < 1e-10

    def test_returns_validation_result(self):
        X, Y = _make_grid_2d(10)
        C = np.ones((10, 10))
        r = compute_errors(C, C * 0.9, 0.1, 0.1, 0.1)
        assert isinstance(r, ValidationResult)
        assert r.t == pytest.approx(0.1)

    def test_larger_error_for_worse_approximation(self):
        X, Y = _make_grid_2d(20)
        C_ref = gaussian_diffusion_2d(X, Y, 0.05, 0.5, 0.5, 1.0, 0.1, 0.01)
        dx = dy = 1.0 / 19
        r_good = compute_errors(C_ref * 1.01, C_ref, 0.05, dx, dy)
        r_bad  = compute_errors(C_ref * 1.10, C_ref, 0.05, dx, dy)
        assert r_bad.l2_error > r_good.l2_error


class TestValidate2DDiffusion:
    """Интеграционный тест: численная схема сходится к аналитике."""

    def _solver_config(self):
        return {
            "simulation": {"dimensions": 2},
            "domain": {"x_min": 0.0, "x_max": 1.0, "y_min": 0.0, "y_max": 1.0},
            "grid": {"nx": 48, "ny": 48},
            "time": {"t_start": 0.0, "t_end": 0.05, "dt": 0.002,
                     "adaptive_dt": True, "cfl_target": 0.4},
            "velocity": {"type": "uniform", "vx": 0.0, "vy": 0.0},
            "diffusion": {"Dx": 0.01, "Dy": 0.01},
            "reaction": {"decay_rate": 0.0, "source": {"enabled": False}},
            "initial_condition": {"type": "gaussian", "x0": 0.5, "y0": 0.5,
                                  "amplitude": 1.0, "sigma_x": 0.08, "sigma_y": 0.08},
            "boundary_conditions": {"type": "dirichlet",
                                    "left": 0.0, "right": 0.0,
                                    "bottom": 0.0, "top": 0.0},
            "advection_scheme": "upwind",
            "output": {"output_dir": "data/output", "save_interval": 5,
                       "save_csv": False, "save_plots": False, "plot_interval": 100},
            "logging": {"level": "WARNING", "log_file": None},
        }

    def test_l2_relative_error_below_threshold(self):
        from impurity_transport.solver.solver_2d import Solver2D
        cfg = self._solver_config()
        results = validate_2d_diffusion(Solver2D, cfg, sigma=0.08,
                                        val_times=[0.05])
        # Относительная L2 ошибка должна быть < 5% для сетки 48x48
        assert results[0].l2_relative < 0.05, (
            f"L2_relative={results[0].l2_relative:.4f} превышает 5%"
        )

    def test_mass_conservation_error_below_threshold(self):
        from impurity_transport.solver.solver_2d import Solver2D
        cfg = self._solver_config()
        results = validate_2d_diffusion(Solver2D, cfg, sigma=0.08,
                                        val_times=[0.05])
        # Ошибка массы < 10% (граничные условия поглощают массу)
        assert results[0].mass_error_pct < 10.0
