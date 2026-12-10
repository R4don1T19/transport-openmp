# -*- coding: utf-8 -*-
"""Compare the C/OpenMP solver against the sequential Python prototype."""
import sys

import numpy as np

sys.path.insert(0, r"C:\Users\user\Deepseek\NIRold\impurity_transport\src")
sys.path.insert(0, r"C:\Users\user\Deepseek\src\transport_omp")

from impurity_transport.solver.solver_2d import Solver2D  # noqa: E402
from transport_omp import TransportOMP  # noqa: E402


def make_cfg(nx, t_end, bc="dirichlet", vel="uniform", ic="gaussian"):
    return {
        "simulation": {"dimensions": 2},
        "domain": {"x_min": 0.0, "x_max": 1.0, "y_min": 0.0, "y_max": 1.0},
        "grid": {"nx": nx, "ny": nx},
        "time": {"t_start": 0.0, "t_end": t_end, "dt": 0.001,
                 "adaptive_dt": True, "cfl_target": 0.4},
        "velocity": {"type": vel, "vx": 0.1, "vy": 0.0},
        "diffusion": {"Dx": 0.01, "Dy": 0.01},
        "reaction": {"decay_rate": 0.1,
                     "source": {"enabled": True, "type": "gaussian",
                                "x0": 0.2, "y0": 0.5,
                                "amplitude": 1.0, "sigma": 0.05}},
        "initial_condition": {"type": ic, "x0": 0.5, "y0": 0.5,
                              "amplitude": 1.0, "sigma_x": 0.05, "sigma_y": 0.05},
        "boundary_conditions": {"type": bc, "left": 0.0, "right": 0.0,
                                "bottom": 0.0, "top": 0.0},
        "advection_scheme": "upwind",
        "output": {"output_dir": r"C:\Users\user\Deepseek\bench\out",
                   "save_interval": 10, "save_csv": False,
                   "save_plots": False, "plot_interval": 50},
        "logging": {"level": "WARNING", "log_file": None},
    }


cases = [
    ("64 dirichlet uniform gaussian", make_cfg(64, 0.02)),
    ("64 neumann uniform gaussian", make_cfg(64, 0.02, bc="neumann")),
    ("64 dirichlet poiseuille gaussian", make_cfg(64, 0.02, vel="poiseuille")),
    ("128 dirichlet uniform gaussian", make_cfg(128, 0.01)),
]

for name, cfg in cases:
    C_py, t_py, s_py = Solver2D(cfg).run()
    C_c, t_c, s_c, steps = TransportOMP(cfg, nthreads=1).run()
    diff = np.abs(C_py - C_c)
    scale = np.abs(C_py).max()
    print(f"{name}: steps={steps} max|C_py|={scale:.6e} "
          f"max|diff|={diff.max():.3e} rel={diff.max()/max(scale,1e-30):.3e}")
