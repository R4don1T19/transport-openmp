"""Тесты контроля устойчивости и CFL."""

import numpy as np
import pytest

from impurity_transport.solver.stability import (
    StabilityInfo,
    check_and_adapt_2d,
    check_and_adapt_3d,
    diffusion_numbers_2d,
    diffusion_numbers_3d,
)


def _cfg(adaptive=True, cfl_target=0.4):
    return {"time": {"adaptive_dt": adaptive, "cfl_target": cfl_target}}


class TestCFL2D:
    def test_stable_case(self):
        # dt=0.001, dx=dy=0.01, vx=vy=1.0 → CFL = 0.001*(100+100)=0.2
        info = check_and_adapt_2d(0.001, 0.01, 0.01, 1.0, 1.0, _cfg())
        assert info.is_stable is True
        assert info.dt_used == pytest.approx(0.001)

    def test_unstable_adaptive(self):
        # dt=0.1, dx=dy=0.01, vx=vy=1.0 → CFL=20 → адаптируем
        info = check_and_adapt_2d(0.1, 0.01, 0.01, 1.0, 1.0, _cfg(adaptive=True))
        assert info.is_stable is False
        assert info.dt_used < 0.1

    def test_adaptive_dt_respects_cfl_target(self):
        # После адаптации CFL должен быть ≈ cfl_target
        cfl_t = 0.3
        info = check_and_adapt_2d(0.5, 0.01, 0.01, 1.0, 0.0, _cfg(cfl_target=cfl_t))
        # dt_suggested = cfl_t / (|vx|/dx) = 0.3/100 = 0.003
        assert info.dt_suggested == pytest.approx(0.003, rel=1e-6)

    def test_zero_velocity(self):
        # При нулевой скорости CFL=0, dt не меняется
        info = check_and_adapt_2d(0.1, 0.01, 0.01, 0.0, 0.0, _cfg())
        assert info.cfl == pytest.approx(0.0)
        assert info.dt_used == pytest.approx(0.1)

    def test_returns_stability_info(self):
        info = check_and_adapt_2d(0.001, 0.01, 0.01, 0.5, 0.5, _cfg())
        assert isinstance(info, StabilityInfo)


class TestCFL3D:
    def test_stable_case_3d(self):
        # dt=0.001, h=0.01, v=0.5 в каждом направлении
        # CFL = 0.001 * 3 * 50 = 0.15
        info = check_and_adapt_3d(0.001, 0.01, 0.01, 0.01, 0.5, 0.5, 0.5, _cfg())
        assert info.is_stable is True

    def test_unstable_adaptive_3d(self):
        info = check_and_adapt_3d(1.0, 0.01, 0.01, 0.01, 1.0, 1.0, 1.0,
                                  _cfg(adaptive=True))
        assert info.is_stable is False
        assert info.dt_used < 1.0


class TestDiffusionNumbers:
    def test_2d_values(self):
        rx, ry = diffusion_numbers_2d(0.001, 0.01, 0.01, 0.01, 0.02)
        assert rx == pytest.approx(0.01 * 0.001 / 0.01 ** 2)
        assert ry == pytest.approx(0.02 * 0.001 / 0.01 ** 2)

    def test_3d_values(self):
        rx, ry, rz = diffusion_numbers_3d(0.001, 0.01, 0.01, 0.01, 0.01, 0.02, 0.03)
        assert rx == pytest.approx(0.01 * 0.001 / 0.0001)
        assert ry == pytest.approx(0.02 * 0.001 / 0.0001)
        assert rz == pytest.approx(0.03 * 0.001 / 0.0001)
