"""Streamlit GUI для моделирования переноса примесей.

Запуск:
    streamlit run app.py
"""

import io
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

# Добавляем src в путь (позволяет запускать без pip install)
sys.path.insert(0, str(Path(__file__).parent / "src"))

from impurity_transport.solver.solver_2d import Solver2D
from impurity_transport.solver.solver_3d import Solver3D
from impurity_transport.validation.analytical import (
    compute_errors,
    gaussian_advdiff_2d,
    gaussian_diffusion_2d,
    gaussian_diffusion_3d,
    print_validation_report,
)

# ---------------------------------------------------------------------------
# Конфигурация страницы
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Перенос примесей",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Вспомогательные функции построения графиков
# (inline — не зависят от _finalize/plt.close)
# ---------------------------------------------------------------------------

def _heatmap_2d(C, x, y, title="", cmap="hot_r"):
    fig, ax = plt.subplots(figsize=(5, 4))
    vmax = float(C.max()) or 1.0
    im = ax.pcolormesh(y, x, C, cmap=cmap, shading="auto", vmin=0, vmax=vmax)
    fig.colorbar(im, ax=ax, label="C")
    ax.set_xlabel("y"); ax.set_ylabel("x")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def _time_series_fig(times, masses, max_c):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3))
    a1.plot(times, masses, "b-o", ms=3)
    a1.set_xlabel("t"); a1.set_ylabel("Суммарная масса")
    a1.set_title("Сохранение массы")
    a2.plot(times, max_c, "r-o", ms=3)
    a2.set_xlabel("t"); a2.set_ylabel("max(C)")
    a2.set_title("Максимальная концентрация")
    fig.tight_layout()
    return fig


def _evolution_fig(times, snapshots, x, y, n=6):
    n = min(n, len(times))
    idxs = np.linspace(0, len(times) - 1, n, dtype=int)
    cols = min(3, n); rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.5 * rows))
    axes_flat = np.array(axes).flatten()
    vmax = float(max(s.max() for s in snapshots)) or 1.0
    for k, i in enumerate(idxs):
        ax = axes_flat[k]
        im = ax.pcolormesh(y, x, snapshots[i], cmap="hot_r",
                           shading="auto", vmin=0, vmax=vmax)
        ax.set_title(f"t = {times[i]:.3f}")
        ax.set_xlabel("y"); ax.set_ylabel("x")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    for ax in axes_flat[n:]:
        ax.set_visible(False)
    fig.suptitle("Эволюция концентрации", fontsize=12)
    fig.tight_layout()
    return fig


def _slices_fig(C, x, y, z, t):
    nx, ny, nz = C.shape
    vmax = float(C.max()) or 1.0
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, data, xlabel, ylabel, title in [
        (axes[0], C[:, :, nz // 2], "y", "x", f"z={z[nz//2]:.2f}"),
        (axes[1], C[:, ny // 2, :], "z", "x", f"y={y[ny//2]:.2f}"),
        (axes[2], C[nx // 2, :, :], "z", "y", f"x={x[nx//2]:.2f}"),
    ]:
        coords_h = y if "y" == xlabel else z
        coords_v = x if "x" == ylabel else y
        im = ax.pcolormesh(coords_h, coords_v, data, cmap="hot_r",
                           shading="auto", vmin=0, vmax=vmax)
        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
        ax.set_title(f"Срез {title}")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(f"3D срезы,  t = {t:.4f}", fontsize=12)
    fig.tight_layout()
    return fig


def _validation_fig(C_num, C_ana, x, y, t):
    err  = C_num - C_ana
    vmax = max(float(C_ana.max()), float(C_num.max())) or 1.0
    emax = float(np.max(np.abs(err))) or 1e-10
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, data, title, cmap, lo, hi in [
        (axes[0], C_num, "Численное",    "hot_r",  0,    vmax),
        (axes[1], C_ana, "Аналитическое","hot_r",  0,    vmax),
        (axes[2], err,   "Разность",     "RdBu_r", -emax, emax),
    ]:
        im = ax.pcolormesh(y, x, data, cmap=cmap, shading="auto",
                           vmin=lo, vmax=hi)
        ax.set_title(title); ax.set_xlabel("y"); ax.set_ylabel("x")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(f"Сравнение с аналитикой,  t = {t:.4f}", fontsize=12)
    fig.tight_layout()
    return fig


def _cross_section_fig(C, x, y, t, axis="y", C_ana=None):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    if axis == "y":
        idx = len(y) // 2
        ax.plot(x, C[:, idx], "b-", lw=1.5, label="Численное")
        if C_ana is not None:
            ax.plot(x, C_ana[:, idx], "r--", lw=1.5, label="Аналитическое")
        ax.set_xlabel("x")
        ax.set_title(f"Профиль по x при y={y[idx]:.2f},  t={t:.4f}")
    else:
        idx = len(x) // 2
        ax.plot(y, C[idx, :], "b-", lw=1.5, label="Численное")
        if C_ana is not None:
            ax.plot(y, C_ana[idx, :], "r--", lw=1.5, label="Аналитическое")
        ax.set_xlabel("y")
        ax.set_title(f"Профиль по y при x={x[idx]:.2f},  t={t:.4f}")
    ax.set_ylabel("C")
    if C_ana is not None:
        ax.legend()
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Построение конфига из виджетов
# ---------------------------------------------------------------------------

def _build_config(p: dict) -> dict:
    """Собрать словарь конфигурации из параметров панели."""
    dims = p["dims"]
    cfg: dict = {
        "simulation": {"dimensions": dims},
        "domain": {
            "x_min": 0.0, "x_max": 1.0,
            "y_min": 0.0, "y_max": 1.0,
        },
        "grid": {"nx": p["nx"], "ny": p["ny"]},
        "time": {
            "t_start": 0.0, "t_end": p["t_end"],
            "dt": p["dt"], "adaptive_dt": True, "cfl_target": 0.4,
        },
        "velocity": {
            "type": p["vel_type"],
            "vx": p["vx"], "vy": p["vy"],
        },
        "diffusion": {"Dx": p["Dx"], "Dy": p["Dy"]},
        "reaction": {
            "decay_rate": p["decay"],
            "source": {
                "enabled": p["src_enabled"],
                "type": p["src_type"],
                "x0": p["src_x0"], "y0": p["src_y0"],
                "amplitude": p["src_amp"], "sigma": p["src_sigma"],
            },
        },
        "initial_condition": {
            "type": p["ic_type"],
            "x0": 0.5, "y0": 0.5, "z0": 0.5,
            "amplitude": 1.0,
            "sigma_x": p["ic_sigma"], "sigma_y": p["ic_sigma"],
            "sigma_z": p["ic_sigma"],
        },
        "boundary_conditions": {
            "type": "dirichlet",
            "left": p["bc_val"], "right": p["bc_val"],
            "bottom": p["bc_val"], "top": p["bc_val"],
        },
        "advection_scheme": p["adv_scheme"],
        "output": {
            "output_dir": "data/output",
            "save_interval": max(1, int(p["t_end"] / p["dt"] / 20)),
            "save_csv": False, "save_plots": False, "plot_interval": 999,
        },
        "logging": {"level": "WARNING", "log_file": None},
    }

    if dims == 3:
        cfg["domain"].update({"z_min": 0.0, "z_max": 1.0})
        cfg["grid"]["nz"] = p["nz"]
        cfg["velocity"]["vz"] = p["vz"]
        cfg["diffusion"]["Dz"] = p["Dz"]
        cfg["reaction"]["source"]["z0"] = p["src_z0"]
        cfg["initial_condition"]["sigma_z"] = p["ic_sigma"]
        cfg["boundary_conditions"].update({
            "x_min": p["bc_val"], "x_max": p["bc_val"],
            "y_min": p["bc_val"], "y_max": p["bc_val"],
            "z_min": p["bc_val"], "z_max": p["bc_val"],
        })

    return cfg


# ---------------------------------------------------------------------------
# Экспорт CSV в память
# ---------------------------------------------------------------------------

def _snapshots_to_csv(times, snapshots, x, y) -> bytes:
    """Сформировать CSV с временными рядами."""
    dx = x[1] - x[0] if len(x) > 1 else 1.0
    dy = y[1] - y[0] if len(y) > 1 else 1.0
    buf = io.StringIO()
    buf.write("time,total_mass,max_concentration,mean_concentration\n")
    for t, C in zip(times, snapshots):
        buf.write(
            f"{t:.6e},{float(np.sum(C)*dx*dy):.6e},"
            f"{float(C.max()):.6e},{float(C.mean()):.6e}\n"
        )
    return buf.getvalue().encode("utf-8")


# ---------------------------------------------------------------------------
# Главное приложение
# ---------------------------------------------------------------------------

def main():
    st.title("🌊 Моделирование переноса примесей в сплошных средах")
    st.caption(
        "Численное решение уравнения адвекции-диффузии-реакции "
        "методом ADI (2D Peaceman-Rachford / 3D Douglas-Rachford)"
    )

    # ----------------------------------------------------------------
    # Боковая панель — параметры
    # ----------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Параметры симуляции")

        dims = st.radio("Размерность", [2, 3], horizontal=True)

        # --- Сетка и время ---
        with st.expander("📐 Сетка и время", expanded=True):
            c1, c2 = st.columns(2)
            nx = c1.slider("nx", 16, 128, 48, 8)
            ny = c2.slider("ny", 16, 128, 48, 8)
            nz = 16
            if dims == 3:
                nz = st.slider("nz", 8, 48, 16, 8)
                st.info("💡 Для 3D рекомендуется ≤ 32³ — расчёт занимает ~5-15 с")

            c3, c4 = st.columns(2)
            t_end = c3.number_input("t_end", 0.01, 5.0, 0.5, 0.05, format="%.2f")
            dt    = c4.number_input("dt",    1e-4, 0.1, 0.005, 0.001, format="%.4f")

        # --- Скорость ---
        with st.expander("💨 Скорость", expanded=True):
            vel_type = st.selectbox("Тип потока", ["uniform", "poiseuille"])
            c1, c2 = st.columns(2)
            vx = c1.number_input("vx", -2.0, 2.0, 0.1, 0.05, format="%.3f")
            vy = c2.number_input("vy", -2.0, 2.0, 0.0, 0.05, format="%.3f")
            vz = 0.0
            if dims == 3:
                vz = st.number_input("vz", -2.0, 2.0, 0.0, 0.05, format="%.3f")
            if vel_type == "poiseuille":
                st.caption("Профиль Пуазейля: vx — макс. скорость в центре канала")

        # --- Диффузия ---
        with st.expander("🔬 Диффузия"):
            c1, c2 = st.columns(2)
            Dx = c1.number_input("Dx", 1e-4, 1.0, 0.01, 0.005, format="%.4f")
            Dy = c2.number_input("Dy", 1e-4, 1.0, 0.01, 0.005, format="%.4f")
            Dz = 0.01
            if dims == 3:
                Dz = st.number_input("Dz", 1e-4, 1.0, 0.01, 0.005, format="%.4f")

        # --- Реакция и источник ---
        with st.expander("⚗️ Реакция / Источник"):
            decay = st.slider("Распад λ", 0.0, 5.0, 0.0, 0.1)
            src_enabled = st.toggle("Включить источник", value=True)
            if src_enabled:
                src_type = st.selectbox("Тип источника", ["gaussian", "constant"])
                cc1, cc2 = st.columns(2)
                src_x0 = cc1.number_input("x₀ источника", 0.0, 1.0, 0.2, 0.05)
                src_y0 = cc2.number_input("y₀ источника", 0.0, 1.0, 0.5, 0.05)
                src_z0 = 0.5
                if dims == 3:
                    src_z0 = st.number_input("z₀ источника", 0.0, 1.0, 0.5, 0.05)
                src_amp   = st.number_input("Амплитуда", 0.1, 10.0, 1.0, 0.1)
                src_sigma = st.number_input("σ источника", 0.01, 0.3, 0.05, 0.01, format="%.3f")
            else:
                src_type = "gaussian"
                src_x0 = src_y0 = src_z0 = 0.5
                src_amp = 1.0; src_sigma = 0.05

        # --- Начальное условие ---
        with st.expander("🎯 Начальное условие"):
            ic_type = st.selectbox("Тип", ["gaussian", "zero", "uniform", "step"])
            ic_sigma = st.slider("σ нач. условия", 0.02, 0.2, 0.07, 0.01)

        # --- Граничные условия ---
        with st.expander("🔲 Граничные условия"):
            bc_val = st.number_input("C на границах (Дирихле)", 0.0, 5.0, 0.0, 0.1)

        # --- Схема адвекции ---
        adv_scheme = st.selectbox("Схема адвекции", ["upwind", "lax_wendroff"])

        st.divider()
        run_btn      = st.button("▶ Запустить симуляцию", type="primary", use_container_width=True)
        validate_btn = st.button("🔍 Запустить + валидация", use_container_width=True)

    # Параметры в словарь
    params = dict(
        dims=dims, nx=nx, ny=ny, nz=nz,
        t_end=t_end, dt=dt,
        vel_type=vel_type, vx=vx, vy=vy, vz=vz,
        Dx=Dx, Dy=Dy, Dz=Dz,
        decay=decay,
        src_enabled=src_enabled, src_type=src_type,
        src_x0=src_x0, src_y0=src_y0, src_z0=src_z0,
        src_amp=src_amp, src_sigma=src_sigma,
        ic_type=ic_type, ic_sigma=ic_sigma,
        bc_val=bc_val, adv_scheme=adv_scheme,
    )

    # ----------------------------------------------------------------
    # Запуск симуляции
    # ----------------------------------------------------------------
    do_validate = validate_btn
    if run_btn or validate_btn:
        config = _build_config(params)

        with st.spinner("⏳ Идёт расчёт..."):
            t0 = time.perf_counter()
            try:
                if dims == 2:
                    solver = Solver2D(config)
                else:
                    solver = Solver3D(config)
                C_final, times, snapshots = solver.run()
                elapsed = time.perf_counter() - t0

                st.session_state["result"] = {
                    "C_final":   C_final,
                    "times":     times,
                    "snapshots": snapshots,
                    "solver":    solver,
                    "config":    config,
                    "dims":      dims,
                    "elapsed":   elapsed,
                    "validate":  do_validate,
                }
            except Exception as e:
                st.error(f"❌ Ошибка симуляции: {e}")
                st.stop()

    # ----------------------------------------------------------------
    # Вывод результатов
    # ----------------------------------------------------------------
    if "result" not in st.session_state:
        st.info("👈 Настройте параметры в боковой панели и нажмите **Запустить**.")
        st.image(
            "https://upload.wikimedia.org/wikipedia/commons/thumb/5/5e/"
            "Advection_of_a_rectangular_pulse.gif/320px-Advection_of_a_rectangular_pulse.gif",
            caption="Пример переноса примеси (адвекция)",
            width=320,
        )
        return

    res     = st.session_state["result"]
    C_final = res["C_final"]
    times   = res["times"]
    snaps   = res["snapshots"]
    solver  = res["solver"]
    config  = res["config"]
    dims    = res["dims"]

    # Метрики в шапке
    dx = solver.dx; dy = solver.dy
    dz = getattr(solver, "dz", 1.0)
    dV = dx * dy * dz

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("⏱ Время расчёта",     f"{res['elapsed']:.2f} с")
    m2.metric("📈 max(C) финал",      f"{float(C_final.max()):.4f}")
    m3.metric("⚖️ Масса финал",       f"{float(np.sum(C_final)*dV):.4e}")
    m4.metric("📷 Снимков сохранено", len(snaps))

    # Вкладки результатов
    tab_vis, tab_ts, tab_cs, tab_val, tab_exp = st.tabs([
        "🗺 Визуализация",
        "📊 Временные ряды",
        "📉 Профили сечений",
        "✅ Валидация",
        "💾 Экспорт",
    ])

    # ── Вкладка 1: Визуализация ─────────────────────────────────────
    with tab_vis:
        if dims == 2:
            st.subheader("Финальное поле C(x,y)")
            fig = _heatmap_2d(C_final, solver.x, solver.y,
                              title=f"t = {times[-1]:.4f}")
            st.pyplot(fig); plt.close(fig)

            st.subheader("Эволюция во времени")
            n_fr = st.slider("Число кадров", 2, 9, 6, key="n_frames")
            fig = _evolution_fig(times, snaps, solver.x, solver.y, n=n_fr)
            st.pyplot(fig); plt.close(fig)
        else:
            st.subheader("Ортогональные срезы финального поля")
            fig = _slices_fig(C_final, solver.x, solver.y, solver.z, times[-1])
            st.pyplot(fig); plt.close(fig)

            st.subheader("Эволюция среза по z во времени")
            n_fr = st.slider("Число кадров", 2, 6, 4, key="n_frames_3d")
            idxs = np.linspace(0, len(times) - 1, n_fr, dtype=int)
            cols = st.columns(min(3, n_fr))
            nz_mid = solver.nz // 2
            vmax = float(max(s.max() for s in snaps)) or 1.0
            for k, idx in enumerate(idxs):
                with cols[k % 3]:
                    fig, ax = plt.subplots(figsize=(4, 3))
                    im = ax.pcolormesh(solver.y, solver.x,
                                      snaps[idx][:, :, nz_mid],
                                      cmap="hot_r", shading="auto",
                                      vmin=0, vmax=vmax)
                    ax.set_title(f"t={times[idx]:.3f}")
                    ax.set_xlabel("y"); ax.set_ylabel("x")
                    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                    fig.tight_layout()
                    st.pyplot(fig); plt.close(fig)

    # ── Вкладка 2: Временные ряды ───────────────────────────────────
    with tab_ts:
        st.subheader("Динамика масcы и максимума концентрации")
        masses = [float(np.sum(C) * dV) for C in snaps]
        max_c  = [float(C.max()) for C in snaps]
        fig = _time_series_fig(times, masses, max_c)
        st.pyplot(fig); plt.close(fig)

        # Таблица последних 10 точек
        st.subheader("Данные (последние 10 шагов)")
        import pandas as pd
        df = pd.DataFrame({
            "t":     times[-10:],
            "масса": masses[-10:],
            "max(C)": max_c[-10:],
        })
        st.dataframe(df.style.format({"t": "{:.4f}", "масса": "{:.4e}", "max(C)": "{:.4e}"}),
                     use_container_width=True)

    # ── Вкладка 3: Профили сечений ──────────────────────────────────
    with tab_cs:
        if dims == 2:
            st.subheader("Профиль концентрации вдоль сечения")
            axis_choice = st.radio("Направление профиля", ["вдоль x (фикс. y)", "вдоль y (фикс. x)"],
                                   horizontal=True)
            axis = "y" if "x" in axis_choice else "x"
            fig = _cross_section_fig(C_final, solver.x, solver.y, times[-1], axis=axis)
            st.pyplot(fig); plt.close(fig)
        else:
            st.subheader("Профили через центр 3D области")
            nz_mid = solver.nz // 2
            C_slice = C_final[:, :, nz_mid]
            fig = _cross_section_fig(C_slice, solver.x, solver.y, times[-1], axis="y")
            st.pyplot(fig); plt.close(fig)

    # ── Вкладка 4: Валидация ────────────────────────────────────────
    with tab_val:
        st.subheader("Сравнение с аналитическим решением")

        if not res.get("validate", False):
            st.info("Нажмите **Запустить + валидация** для сравнения с аналитикой.")
        else:
            t_val = times[-1]
            dom   = config["domain"]
            cx    = (dom["x_min"] + dom["x_max"]) / 2.0
            cy    = (dom["y_min"] + dom["y_max"]) / 2.0
            D     = float(config["diffusion"]["Dx"])
            vx_v  = float(config["velocity"]["vx"])
            vy_v  = float(config["velocity"]["vy"])
            sigma = float(config["initial_condition"].get("sigma_x", 0.08))

            if dims == 2:
                if abs(vx_v) < 1e-10 and abs(vy_v) < 1e-10:
                    C_ana = gaussian_diffusion_2d(
                        solver.X, solver.Y, t_val, cx, cy, 1.0, sigma, D
                    )
                    label = "Чистая диффузия (Гаусс)"
                else:
                    C_ana = gaussian_advdiff_2d(
                        solver.X, solver.Y, t_val,
                        cx, cy, 1.0, sigma, D, vx_v, vy_v
                    )
                    label = "Адвекция-диффузия (Гаусс)"

                result = compute_errors(C_final, C_ana, t_val, dx, dy)

                # Метрики ошибок
                e1, e2, e3, e4 = st.columns(4)
                e1.metric("L₂ ошибка",    f"{result.l2_error:.3e}")
                e2.metric("L₂ относит.",  f"{result.l2_relative:.3e}")
                e3.metric("L∞ ошибка",    f"{result.linf_error:.3e}")
                e4.metric("Ошибка массы", f"{result.mass_error_pct:.2f}%")

                st.caption(
                    f"**Тип сравнения:** {label}.  "
                    "Ненулевая L₂ при поглощающих граничных условиях — "
                    "аналитика предполагает бесконечную область."
                )

                # График сравнения
                fig = _validation_fig(C_final, C_ana, solver.x, solver.y, t_val)
                st.pyplot(fig); plt.close(fig)

            else:
                cz  = (dom["z_min"] + dom["z_max"]) / 2.0
                C_ana = gaussian_diffusion_3d(
                    solver.X, solver.Y, solver.Z,
                    t_val, cx, cy, cz, 1.0, sigma, D
                )
                result = compute_errors(C_final, C_ana, t_val, dx, dy, dz)
                e1, e2, e3, e4 = st.columns(4)
                e1.metric("L₂ ошибка",    f"{result.l2_error:.3e}")
                e2.metric("L₂ относит.",  f"{result.l2_relative:.3e}")
                e3.metric("L∞ ошибка",    f"{result.linf_error:.3e}")
                e4.metric("Ошибка массы", f"{result.mass_error_pct:.2f}%")

    # ── Вкладка 5: Экспорт ──────────────────────────────────────────
    with tab_exp:
        st.subheader("💾 Сохранение результатов")

        # CSV временного ряда
        csv_bytes = _snapshots_to_csv(times, snaps, solver.x, solver.y)
        st.download_button(
            label="⬇ Скачать time_series.csv",
            data=csv_bytes,
            file_name=f"time_series_{dims}d.csv",
            mime="text/csv",
        )

        # PNG финального поля
        if dims == 2:
            fig = _heatmap_2d(C_final, solver.x, solver.y,
                              title=f"Финальное поле  t={times[-1]:.4f}")
        else:
            fig = _slices_fig(C_final, solver.x, solver.y, solver.z, times[-1])

        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
        plt.close(fig)
        st.download_button(
            label="⬇ Скачать final_field.png",
            data=buf.getvalue(),
            file_name=f"final_field_{dims}d.png",
            mime="image/png",
        )

        st.divider()
        st.subheader("📋 Текущий конфиг (JSON)")
        import json
        st.code(json.dumps(config, indent=2, ensure_ascii=False), language="json")


if __name__ == "__main__":
    main()
