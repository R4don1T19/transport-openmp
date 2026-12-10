# -*- coding: utf-8 -*-
"""Phase profile of the OpenMP kernel."""
import ctypes
import sys

import numpy as np

sys.path.insert(0, r"C:\Users\user\Deepseek\src\transport_omp")
from transport_omp import TransportOMP, _load  # noqa: E402

PH = ["reaction", "apply_Ly", "rhs1", "solve_x", "apply_Lx", "rhs2", "solve_y"]


def make_cfg(nx, steps=50):
    dt = 0.001
    return {
        "simulation": {"dimensions": 2},
        "domain": {"x_min": 0.0, "x_max": 1.0, "y_min": 0.0, "y_max": 1.0},
        "grid": {"nx": nx, "ny": nx},
        "time": {"t_start": 0.0, "t_end": steps * dt, "dt": dt,
                 "adaptive_dt": True, "cfl_target": 0.4},
        "velocity": {"type": "uniform", "vx": 0.1, "vy": 0.0},
        "diffusion": {"Dx": 0.01, "Dy": 0.01},
        "reaction": {"decay_rate": 0.1,
                     "source": {"enabled": True, "type": "gaussian",
                                "x0": 0.2, "y0": 0.5, "amplitude": 1.0,
                                "sigma": 0.05}},
        "initial_condition": {"type": "gaussian", "x0": 0.5, "y0": 0.5,
                              "amplitude": 1.0, "sigma_x": 0.05,
                              "sigma_y": 0.05},
        "boundary_conditions": {"type": "dirichlet", "left": 0.0, "right": 0.0,
                                "bottom": 0.0, "top": 0.0},
        "advection_scheme": "upwind",
        "output": {"output_dir": ".", "save_interval": 10, "save_csv": False,
                   "save_plots": False, "plot_interval": 50},
        "logging": {"level": "WARNING", "log_file": None},
    }


lib = _load()
lib.transport_stats.argtypes = [ctypes.POINTER(ctypes.c_double)]
lib.transport_stats_reset.argtypes = []

for nt in (1, 6):
    for nx in (512, 1024):
        solver = TransportOMP(make_cfg(nx), nthreads=nt)
        lib.transport_stats_reset()
        C, _, _, steps = solver.run(keep_snapshots=False)
        buf = (ctypes.c_double * 8)()
        lib.transport_stats(buf)
        vals = [buf[i] for i in range(7)]
        total = sum(vals)
        parts = "  ".join(f"{PH[i]}={vals[i]:.3f}({100*vals[i]/total:.0f}%)"
                          for i in range(7))
        print(f"threads={nt} nx={nx}: total={total:.3f}s  {parts}", flush=True)
