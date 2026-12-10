"""Тесты вычисления члена реакции/источника."""

import numpy as np
import pytest

from impurity_transport.solver.reaction import compute_reaction_2d, compute_reaction_3d


def _make_cfg_2d(decay=0.0, source_enabled=False, src_type="gaussian"):
    return {
        "reaction": {
            "decay_rate": decay,
            "source": {
                "enabled": source_enabled,
                "type": src_type,
                "x0": 0.5, "y0": 0.5,
                "amplitude": 1.0, "sigma": 0.1,
            },
        }
    }


def _make_cfg_3d(decay=0.0, source_enabled=False):
    return {
        "reaction": {
            "decay_rate": decay,
            "source": {
                "enabled": source_enabled,
                "type": "gaussian",
                "x0": 0.5, "y0": 0.5, "z0": 0.5,
                "amplitude": 1.0, "sigma": 0.1,
            },
        }
    }


class TestReaction2D:
    def setup_method(self):
        n = 20
        x = np.linspace(0, 1, n)
        y = np.linspace(0, 1, n)
        self.X, self.Y = np.meshgrid(x, y, indexing="ij")
        self.C = np.ones((n, n))

    def test_zero_decay_no_source(self):
        cfg = _make_cfg_2d(decay=0.0, source_enabled=False)
        R = compute_reaction_2d(self.C, self.X, self.Y, 0.0, cfg)
        assert np.allclose(R, 0.0)

    def test_linear_decay(self):
        lam = 0.5
        cfg = _make_cfg_2d(decay=lam, source_enabled=False)
        R = compute_reaction_2d(self.C, self.X, self.Y, 0.0, cfg)
        assert np.allclose(R, -lam * self.C)

    def test_gaussian_source_positive(self):
        cfg = _make_cfg_2d(decay=0.0, source_enabled=True, src_type="gaussian")
        R = compute_reaction_2d(self.C, self.X, self.Y, 0.0, cfg)
        # Источник всегда положительный
        assert np.all(R >= 0.0)
        # Максимум источника у центра (0.5, 0.5)
        i_max, j_max = np.unravel_index(np.argmax(R), R.shape)
        assert 0.4 <= self.X[i_max, j_max] <= 0.6
        assert 0.4 <= self.Y[i_max, j_max] <= 0.6

    def test_constant_source(self):
        cfg = _make_cfg_2d(decay=0.0, source_enabled=True, src_type="constant")
        R = compute_reaction_2d(np.zeros_like(self.C), self.X, self.Y, 0.0, cfg)
        assert np.allclose(R, 1.0)

    def test_combined_decay_and_source(self):
        lam = 1.0
        cfg = _make_cfg_2d(decay=lam, source_enabled=True, src_type="constant")
        R = compute_reaction_2d(self.C, self.X, self.Y, 0.0, cfg)
        # R = -1*C + 1 = 0 для C=1
        assert np.allclose(R, 0.0, atol=1e-12)

    def test_unknown_source_type_raises(self):
        cfg = _make_cfg_2d(source_enabled=True, src_type="invalid_type")
        with pytest.raises(ValueError, match="Неизвестный тип источника"):
            compute_reaction_2d(self.C, self.X, self.Y, 0.0, cfg)


class TestReaction3D:
    def setup_method(self):
        n = 8
        x = np.linspace(0, 1, n)
        y = np.linspace(0, 1, n)
        z = np.linspace(0, 1, n)
        self.X, self.Y, self.Z = np.meshgrid(x, y, z, indexing="ij")
        self.C = np.ones((n, n, n))

    def test_zero_decay_no_source(self):
        cfg = _make_cfg_3d(decay=0.0, source_enabled=False)
        R = compute_reaction_3d(self.C, self.X, self.Y, self.Z, 0.0, cfg)
        assert np.allclose(R, 0.0)

    def test_linear_decay_3d(self):
        lam = 2.0
        cfg = _make_cfg_3d(decay=lam, source_enabled=False)
        R = compute_reaction_3d(self.C, self.X, self.Y, self.Z, 0.0, cfg)
        assert np.allclose(R, -lam * self.C)

    def test_gaussian_source_3d_positive(self):
        cfg = _make_cfg_3d(decay=0.0, source_enabled=True)
        R = compute_reaction_3d(self.C, self.X, self.Y, self.Z, 0.0, cfg)
        assert np.all(R >= 0.0)
