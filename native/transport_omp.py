"""ctypes wrapper around the OpenMP C solver (transport_omp.dll)."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

__all__ = ["Params", "TransportOMP", "lib_path"]


class Params(ctypes.Structure):
    _fields_ = [
        ("nx", ctypes.c_int), ("ny", ctypes.c_int),
        ("x_min", ctypes.c_double), ("x_max", ctypes.c_double),
        ("y_min", ctypes.c_double), ("y_max", ctypes.c_double),
        ("t_start", ctypes.c_double), ("t_end", ctypes.c_double),
        ("dt", ctypes.c_double),
        ("adaptive_dt", ctypes.c_int),
        ("cfl_target", ctypes.c_double),
        ("vel_type", ctypes.c_int),
        ("vx", ctypes.c_double), ("vy", ctypes.c_double),
        ("Dx", ctypes.c_double), ("Dy", ctypes.c_double),
        ("decay_rate", ctypes.c_double),
        ("source_enabled", ctypes.c_int), ("source_type", ctypes.c_int),
        ("src_x0", ctypes.c_double), ("src_y0", ctypes.c_double),
        ("src_amp", ctypes.c_double), ("src_sigma", ctypes.c_double),
        ("ic_type", ctypes.c_int), ("ic_x0", ctypes.c_double),
        ("ic_y0", ctypes.c_double), ("ic_amp", ctypes.c_double),
        ("ic_sx", ctypes.c_double), ("ic_sy", ctypes.c_double),
        ("bc_type", ctypes.c_int), ("bc_left", ctypes.c_double),
        ("bc_right", ctypes.c_double), ("bc_bottom", ctypes.c_double),
        ("bc_top", ctypes.c_double),
        ("save_interval", ctypes.c_int),
    ]


def lib_path() -> Path:
    env = os.environ.get("TRANSPORT_OMP_DLL")
    if env:
        return Path(env)
    here = Path(__file__).resolve().parent
    return here / "transport_omp.dll"


_lib = None


def _load():
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(str(lib_path()))
        _lib.transport_run.restype = ctypes.c_int
        _lib.transport_run.argtypes = [
            ctypes.POINTER(Params),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        _lib.transport_set_threads.restype = ctypes.c_int
        _lib.transport_set_threads.argtypes = [ctypes.c_int]
        _lib.transport_get_threads.restype = ctypes.c_int
        _lib.transport_get_threads.argtypes = []
    return _lib


_IC = {"gaussian": 0, "uniform": 1, "zero": 2, "step": 3}
_SRC = {"none": 0, "gaussian": 1, "constant": 2}
_VEL = {"uniform": 0, "poiseuille": 1}


def params_from_config(cfg: dict) -> Params:
    p = Params()
    dom, grid, tm = cfg["domain"], cfg["grid"], cfg["time"]
    p.nx, p.ny = int(grid["nx"]), int(grid["ny"])
    p.x_min, p.x_max = float(dom["x_min"]), float(dom["x_max"])
    p.y_min, p.y_max = float(dom["y_min"]), float(dom["y_max"])
    p.t_start, p.t_end, p.dt = float(tm["t_start"]), float(tm["t_end"]), float(tm["dt"])
    p.adaptive_dt = 1 if tm.get("adaptive_dt", True) else 0
    p.cfl_target = float(tm.get("cfl_target", 0.4))

    vel = cfg["velocity"]
    p.vel_type = _VEL[vel.get("type", "uniform")]
    p.vx, p.vy = float(vel.get("vx", 0.0)), float(vel.get("vy", 0.0))

    diff = cfg["diffusion"]
    p.Dx, p.Dy = float(diff["Dx"]), float(diff["Dy"])

    react = cfg.get("reaction", {})
    p.decay_rate = float(react.get("decay_rate", 0.0))
    src = react.get("source", {})
    p.source_enabled = 1 if src.get("enabled", False) else 0
    p.source_type = _SRC[src.get("type", "none")]
    p.src_x0 = float(src.get("x0", 0.0))
    p.src_y0 = float(src.get("y0", 0.0))
    p.src_amp = float(src.get("amplitude", 1.0))
    p.src_sigma = float(src.get("sigma", 0.05))

    ic = cfg.get("initial_condition", {})
    p.ic_type = _IC[ic.get("type", "gaussian")]
    p.ic_x0, p.ic_y0 = float(ic.get("x0", 0.0)), float(ic.get("y0", 0.0))
    p.ic_amp = float(ic.get("amplitude", 1.0))
    p.ic_sx = float(ic.get("sigma_x", 0.05))
    p.ic_sy = float(ic.get("sigma_y", 0.05))

    bc = cfg["boundary_conditions"]
    p.bc_type = 1 if bc.get("type") == "neumann" else 0
    p.bc_left = float(bc.get("left", 0.0))
    p.bc_right = float(bc.get("right", 0.0))
    p.bc_bottom = float(bc.get("bottom", 0.0))
    p.bc_top = float(bc.get("top", 0.0))

    p.save_interval = int(cfg.get("output", {}).get("save_interval", 10))
    return p


class TransportOMP:
    """Runs the C/OpenMP solver for a config dict."""

    def __init__(self, cfg: dict, nthreads: int | None = None) -> None:
        self.cfg = cfg
        self.params = params_from_config(cfg)
        self.lib = _load()
        if nthreads is not None:
            self.lib.transport_set_threads(int(nthreads))

    @property
    def threads(self) -> int:
        return int(self.lib.transport_get_threads())

    def run(self, keep_snapshots: bool = True):
        p = self.params
        n = p.nx * p.ny
        c_out = np.zeros(n, dtype=np.float64)

        if keep_snapshots:
            max_snap = int((p.t_end - p.t_start) / p.dt) + 2
            cap = min(max_snap, 10000)
            times = np.zeros(cap, dtype=np.float64)
            fields = np.zeros(cap * n, dtype=np.float64)
        else:
            cap = 0
            times = np.zeros(1, dtype=np.float64)
            fields = np.zeros(1, dtype=np.float64)

        count = ctypes.c_int(0)
        steps = self.lib.transport_run(
            ctypes.byref(p), c_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            times.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            fields.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            cap, ctypes.byref(count),
        )

        C = c_out.reshape((p.ny, p.nx)).T  # -> (nx, ny) like the Python model
        if not keep_snapshots:
            return C, None, None, steps

        k = count.value
        snap_times = times[:k]
        snaps = [fields[i * n:(i + 1) * n].reshape((p.ny, p.nx)).T.copy() for i in range(k)]
        return C, snap_times, snaps, steps
