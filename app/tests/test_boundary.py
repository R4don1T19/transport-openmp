"""Тесты граничных условий Дирихле."""

import numpy as np
import pytest

from impurity_transport.solver.boundary import (
    apply_dirichlet_2d,
    apply_dirichlet_3d,
    apply_dirichlet,
)


class TestDirichlet2D:
    BC = {"left": 1.0, "right": 2.0, "bottom": 3.0, "top": 4.0}

    def test_left_boundary(self):
        # Углы принадлежат двум границам — проверяем только внутренние узлы границы
        C = np.zeros((10, 10))
        apply_dirichlet_2d(C, self.BC)
        assert np.all(C[0, 1:-1] == 1.0)

    def test_right_boundary(self):
        C = np.zeros((10, 10))
        apply_dirichlet_2d(C, self.BC)
        assert np.all(C[-1, 1:-1] == 2.0)

    def test_bottom_boundary(self):
        C = np.zeros((10, 10))
        apply_dirichlet_2d(C, self.BC)
        assert np.all(C[:, 0] == 3.0)

    def test_top_boundary(self):
        C = np.zeros((10, 10))
        apply_dirichlet_2d(C, self.BC)
        assert np.all(C[:, -1] == 4.0)

    def test_interior_untouched(self):
        C = np.ones((10, 10)) * 99.0
        apply_dirichlet_2d(C, self.BC)
        assert np.all(C[1:-1, 1:-1] == 99.0)

    def test_inplace_modification(self):
        C = np.zeros((5, 5))
        result = apply_dirichlet_2d(C, self.BC)
        assert result is C  # изменяет тот же объект


class TestDirichlet3D:
    BC = {
        "x_min": 1.0, "x_max": 2.0,
        "y_min": 3.0, "y_max": 4.0,
        "z_min": 5.0, "z_max": 6.0,
    }

    def test_all_faces(self):
        # Проверяем внутренние узлы каждой грани (без рёбер и углов)
        C = np.zeros((8, 8, 8))
        apply_dirichlet_3d(C, self.BC)
        assert np.all(C[0,  1:-1, 1:-1] == 1.0)
        assert np.all(C[-1, 1:-1, 1:-1] == 2.0)
        assert np.all(C[1:-1, 0,  1:-1] == 3.0)
        assert np.all(C[1:-1, -1, 1:-1] == 4.0)
        assert np.all(C[1:-1, 1:-1, 0]  == 5.0)
        assert np.all(C[1:-1, 1:-1, -1] == 6.0)

    def test_interior_untouched(self):
        C = np.ones((8, 8, 8)) * 42.0
        apply_dirichlet_3d(C, self.BC)
        assert np.all(C[1:-1, 1:-1, 1:-1] == 42.0)


class TestDispatcher:
    def test_dispatch_2d(self):
        BC = {"left": 0.0, "right": 0.0, "bottom": 0.0, "top": 0.0}
        C = np.ones((6, 6))
        apply_dirichlet(C, BC, dims=2)
        assert np.all(C[0, :] == 0.0)

    def test_dispatch_3d(self):
        BC = {"x_min": 0.0, "x_max": 0.0, "y_min": 0.0,
              "y_max": 0.0, "z_min": 0.0, "z_max": 0.0}
        C = np.ones((4, 4, 4))
        apply_dirichlet(C, BC, dims=3)
        assert np.all(C[0, :, :] == 0.0)

    def test_invalid_dims(self):
        with pytest.raises(ValueError, match="dims"):
            apply_dirichlet(np.zeros((4, 4)), {}, dims=1)
