# -*- coding: utf-8 -*-
"""Baseline timing of the old (pure Python) 2D solver."""
import json
import os
import sys
import time

import numpy as np

SRC = r"C:\Users\user\Deepseek\NIRold\impurity_transport\src"
sys.path.insert(0, SRC)

from impurity_transport.solver.solver_2d import Solver2D  # noqa: E402

OUT = r"C:\Users\user\Deepseek\bench"
os.makedirs(OUT, exist_ok=True)


def make_cfg(nx, ny, t_end=0.2, dt=0.001):
    return {
        "simulation": {"dimensions": 2},
        "domain": {"x_min": 0.0, "x_max": 1.0, "y_min": 0.0, "y_max": 1.0},
        "grid": {"nx": nx, "ny": ny},
        "time": {"t_start": 0.0, "t_end": t_end, "dt": dt,
                 "adaptive_dt": True, "cfl_target": 0.4},
        "velocity": {"type": "uniform", "vx": 0.1, "vy": 0.0},
        "diffusion": {"Dx": 0.01, "Dy": 0.01},
        "reaction": {"decay_rate": 0.1,
                     "source": {"enabled": True, "type": "gaussian",
                                "x0": 0.2, "y0": 0.5,
                                "amplitude": 1.0, "sigma": 0.05}},
        "initial_condition": {"type": "gaussian", "x0": 0.5, "y0": 0.5,
                              "amplitude": 1.0, "sigma_x": 0.05, "sigma_y": 0.05},
        "boundary_conditions": {"type": "dirichlet", "left": 0.0, "right": 0.0,
                                "bottom": 0.0, "top": 0.0},
        "advection_scheme": "upwind",
        "output": {"output_dir": os.path.join(OUT, "out"), "save_interval": 10,
                   "save_csv": False, "save_plots": False, "plot_interval": 50},
        "logging": {"level": "WARNING", "log_file": None},
    }


results = []
for nx, t_end in [(64, 0.2), (128, 0.2), (256, 0.05)]:
    cfg = make_cfg(nx, nx, t_end=t_end)
    solver = Solver2D(cfg)
    t0 = time.perf_counter()
    C, times, snaps = solver.run()
    elapsed = time.perf_counter() - t0
    steps = len([t for t in times])
    rec = {"nx": nx, "t_end": t_end, "wall_s": round(elapsed, 3),
           "max_C": float(np.max(C)), "mass": float(np.sum(C)),
           "snapshots": len(snaps)}
    results.append(rec)
    print(json.dumps(rec, ensure_ascii=False), flush=True)

with open(os.path.join(OUT, "baseline_python.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("done")
