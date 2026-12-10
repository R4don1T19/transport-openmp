# -*- coding: utf-8 -*-
"""Strong-scaling benchmark of the OpenMP solver."""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, r"C:\Users\user\Deepseek\src\transport_omp")
from transport_omp import TransportOMP  # noqa: E402

OUT = r"C:\Users\user\Deepseek\bench"
os.makedirs(OUT, exist_ok=True)


def make_cfg(nx, steps=100, dt=0.001):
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


GRIDS = [128, 256, 512, 1024]
THREADS = [1, 2, 3, 4, 6]
REPEATS = 2

results = []
for nx in GRIDS:
    cfg = make_cfg(nx, steps=100)
    row = {"nx": nx, "runs": {}}
    for nt in THREADS:
        solver = TransportOMP(cfg, nthreads=nt)
        best = float("inf")
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            C, _, _, steps = solver.run(keep_snapshots=False)
            best = min(best, time.perf_counter() - t0)
        row["runs"][nt] = round(best, 4)
        print(f"nx={nx:5d} threads={nt} time={best:8.4f}s", flush=True)
    base = row["runs"][1]
    row["speedup"] = {nt: round(base / row["runs"][nt], 3) for nt in THREADS}
    row["efficiency"] = {nt: round(base / row["runs"][nt] / nt, 3) for nt in THREADS}
    results.append(row)

with open(os.path.join(OUT, "omp_scaling.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print("\n=== speedup ===")
for row in results:
    print(row["nx"], row["speedup"])
