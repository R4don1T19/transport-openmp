"""Нативный GUI для моделирования переноса примесей.

Запуск:   python gui_app.py
Сборка:   build.bat  (PyInstaller → dist/ImpurityTransport.exe)
"""

import csv
import io
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ------------------------------------------------------------------
# Путь к src (работает и без pip install)
# ------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent / "src"))

from impurity_transport.solver.solver_2d import Solver2D
from impurity_transport.solver.solver_3d import Solver3D
from impurity_transport.validation.analytical import (
    compute_errors,
    convergence_study_2d,
    gaussian_advdiff_2d,
    gaussian_diffusion_2d,
    gaussian_diffusion_3d,
)
from impurity_transport.visualization.plots_2d import make_animation_gif

# ------------------------------------------------------------------
# Тема оформления
# ------------------------------------------------------------------
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

FONT_TITLE  = ("Segoe UI", 22, "bold")
FONT_HEADER = ("Segoe UI", 12, "bold")
FONT_LABEL  = ("Segoe UI", 11)
FONT_SMALL  = ("Segoe UI", 10)
FONT_METRIC = ("Segoe UI", 20, "bold")

CLR_BG      = "#1a1a2e"
CLR_SIDEBAR = "#16213e"
CLR_CARD    = "#0f3460"
CLR_ACCENT  = "#e94560"
CLR_GREEN   = "#4caf50"
CLR_TEXT    = "#eaeaea"


# ==================================================================
# Главное окно приложения
# ==================================================================

class ImpurityApp(ctk.CTk):
    """Главное окно программы."""

    def __init__(self):
        super().__init__()
        self.title("Перенос примесей в сплошных средах")
        self.geometry("1380x860")
        self.minsize(1100, 700)
        self.configure(fg_color=CLR_BG)

        self._result: dict | None = None        # последний результат
        self._canvases: list = []               # активные matplotlib-канвасы
        self._sim_thread: threading.Thread | None = None

        # Состояние анимации
        self._anim_playing: bool = False
        self._anim_after_id: str | None = None
        self._anim_frame_idx: int = 0
        self._anim_mesh = None
        self._anim_canvas = None
        self._anim_title_obj = None

        self._build_ui()

    # ----------------------------------------------------------------
    # Построение интерфейса
    # ----------------------------------------------------------------

    def _build_ui(self):
        """Собрать главное окно: боковая панель + рабочая область."""
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._build_sidebar()
        self._build_workspace()

    # ── Боковая панель ──────────────────────────────────────────────

    def _build_sidebar(self):
        sidebar = ctk.CTkFrame(self, width=310, corner_radius=0,
                               fg_color=CLR_SIDEBAR)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)
        sidebar.grid_rowconfigure(1, weight=1)

        # Заголовок
        ctk.CTkLabel(sidebar, text="⚙ Параметры",
                     font=FONT_TITLE, text_color=CLR_TEXT
                     ).grid(row=0, column=0, padx=16, pady=(18, 8), sticky="w")

        # Прокручиваемая область параметров
        scroll = ctk.CTkScrollableFrame(sidebar, fg_color="transparent")
        scroll.grid(row=1, column=0, sticky="nsew", padx=6, pady=4)
        scroll.grid_columnconfigure(0, weight=1)

        self._fill_params(scroll)

        # Кнопки управления
        btn_frame = ctk.CTkFrame(sidebar, fg_color="transparent")
        btn_frame.grid(row=2, column=0, padx=10, pady=(4, 6), sticky="ew")
        btn_frame.grid_columnconfigure((0, 1), weight=1)

        self.btn_run = ctk.CTkButton(
            btn_frame, text="▶  Запустить",
            font=FONT_HEADER, height=40,
            command=self._run,
        )
        self.btn_run.grid(row=0, column=0, padx=(0, 4), pady=4, sticky="ew")

        self.btn_val = ctk.CTkButton(
            btn_frame, text="🔍  + Валидация",
            font=FONT_LABEL, height=40,
            fg_color=CLR_CARD, hover_color="#1a5276",
            command=lambda: self._run(validate=True),
        )
        self.btn_val.grid(row=0, column=1, padx=(4, 0), pady=4, sticky="ew")

        # Прогресс-бар
        self.progress = ctk.CTkProgressBar(sidebar, mode="indeterminate",
                                           height=6)
        self.progress.grid(row=3, column=0, padx=10, pady=(0, 2), sticky="ew")
        self.progress.set(0)

        # Строка статуса
        self.lbl_status = ctk.CTkLabel(sidebar, text="Готов",
                                       font=FONT_SMALL,
                                       text_color="#aaaaaa")
        self.lbl_status.grid(row=4, column=0, padx=10, pady=(0, 8))

    def _fill_params(self, parent: ctk.CTkScrollableFrame):
        """Разместить все виджеты параметров внутри прокручиваемой панели."""
        r = 0  # текущая строка

        # ── Размерность ──
        self._sec(parent, r, "Размерность задачи"); r += 1
        self.var_dims = ctk.StringVar(value="2D")
        seg = ctk.CTkSegmentedButton(parent,
                                     values=["2D", "3D"],
                                     variable=self.var_dims,
                                     command=self._on_dims_change)
        seg.grid(row=r, column=0, padx=8, pady=4, sticky="ew"); r += 1

        # ── Сетка ──
        self._sec(parent, r, "Сетка и время"); r += 1
        self.var_nx = self._slider_row(parent, r, "nx",  16, 128, 48); r += 1
        self.var_ny = self._slider_row(parent, r, "ny",  16, 128, 48); r += 1
        self.frm_nz = ctk.CTkFrame(parent, fg_color="transparent")
        self.frm_nz.grid(row=r, column=0, sticky="ew"); r += 1
        self.var_nz = self._slider_row(self.frm_nz, 0, "nz", 8, 48, 16)

        self.var_tend = self._entry_row(parent, r, "t_end",  "0.5");  r += 1
        self.var_dt   = self._entry_row(parent, r, "dt",     "0.005"); r += 1

        # ── Скорость ──
        self._sec(parent, r, "Скорость"); r += 1
        self.var_veltype = self._combo_row(
            parent, r, "Тип потока", ["uniform", "poiseuille"]); r += 1
        self.var_vx = self._entry_row(parent, r, "vx", "0.1");  r += 1
        self.var_vy = self._entry_row(parent, r, "vy", "0.0");  r += 1
        self.frm_vz = ctk.CTkFrame(parent, fg_color="transparent")
        self.frm_vz.grid(row=r, column=0, sticky="ew"); r += 1
        self.var_vz = self._entry_row(self.frm_vz, 0, "vz", "0.0")

        # ── Диффузия ──
        self._sec(parent, r, "Диффузия"); r += 1
        self.var_Dx = self._entry_row(parent, r, "Dx", "0.01"); r += 1
        self.var_Dy = self._entry_row(parent, r, "Dy", "0.01"); r += 1
        self.frm_Dz = ctk.CTkFrame(parent, fg_color="transparent")
        self.frm_Dz.grid(row=r, column=0, sticky="ew"); r += 1
        self.var_Dz = self._entry_row(self.frm_Dz, 0, "Dz", "0.01")

        # ── Реакция ──
        self._sec(parent, r, "Реакция / Источник"); r += 1
        self.var_decay = self._slider_row(parent, r, "Распад λ", 0.0, 5.0, 0.0,
                                          is_float=True); r += 1

        sw_frame = ctk.CTkFrame(parent, fg_color="transparent")
        sw_frame.grid(row=r, column=0, padx=8, pady=2, sticky="ew"); r += 1
        ctk.CTkLabel(sw_frame, text="Источник", font=FONT_LABEL,
                     text_color=CLR_TEXT).pack(side="left")
        self.var_src = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(sw_frame, text="", variable=self.var_src,
                      command=self._on_src_toggle).pack(side="right")

        self.frm_src = ctk.CTkFrame(parent, fg_color="transparent")
        self.frm_src.grid(row=r, column=0, sticky="ew"); r += 1
        self.frm_src.grid_columnconfigure(0, weight=1)
        self.var_srctype  = self._combo_row(self.frm_src, 0, "Тип источника",
                                            ["gaussian", "constant"])
        self.var_src_x0   = self._entry_row(self.frm_src, 1, "x₀", "0.2")
        self.var_src_y0   = self._entry_row(self.frm_src, 2, "y₀", "0.5")
        self.var_src_amp  = self._entry_row(self.frm_src, 3, "Амплитуда", "1.0")
        self.var_src_sig  = self._entry_row(self.frm_src, 4, "σ", "0.05")

        # ── Начальное условие ──
        self._sec(parent, r, "Начальное условие"); r += 1
        self.var_ictype = self._combo_row(
            parent, r, "Тип", ["gaussian", "zero", "uniform", "step"]); r += 1
        self.var_icsig = self._slider_row(parent, r, "σ нач.", 0.02, 0.2, 0.07,
                                          is_float=True); r += 1

        # ── Граничные условия ──
        self._sec(parent, r, "Граничные условия"); r += 1
        self.var_bctype = self._combo_row(
            parent, r, "Тип ГУ", ["dirichlet", "neumann"]); r += 1
        self.var_bctype.trace_add("write", self._on_bctype_change)
        self.frm_bc_val = ctk.CTkFrame(parent, fg_color="transparent")
        self.frm_bc_val.grid(row=r, column=0, sticky="ew"); r += 1
        self.frm_bc_val.grid_columnconfigure(0, weight=1)
        self.var_bc = self._entry_row(self.frm_bc_val, 0, "C на границах", "0.0")

        # Схема адвекции
        self._sec(parent, r, "Схема адвекции"); r += 1
        self.var_adv = self._combo_row(
            parent, r, "Схема", ["upwind", "lax_wendroff"]); r += 1

        # ── Отображение ──
        self._sec(parent, r, "Отображение"); r += 1
        sw_vel = ctk.CTkFrame(parent, fg_color="transparent")
        sw_vel.grid(row=r, column=0, padx=8, pady=2, sticky="ew"); r += 1
        ctk.CTkLabel(sw_vel, text="Поле скорости", font=FONT_LABEL,
                     text_color=CLR_TEXT).pack(side="left")
        self.var_show_vel = ctk.BooleanVar(value=False)
        ctk.CTkSwitch(sw_vel, text="", variable=self.var_show_vel).pack(side="right")

        # Скрыть 3D-поля по умолчанию (2D режим)
        self.frm_nz.grid_remove()
        self.frm_vz.grid_remove()
        self.frm_Dz.grid_remove()

    # ── Рабочая область ─────────────────────────────────────────────

    def _build_workspace(self):
        workspace = ctk.CTkFrame(self, fg_color=CLR_BG, corner_radius=0)
        workspace.grid(row=0, column=1, sticky="nsew", padx=(0, 0))
        workspace.grid_rowconfigure(1, weight=1)
        workspace.grid_columnconfigure(0, weight=1)

        # Метрики
        metrics = ctk.CTkFrame(workspace, fg_color="transparent")
        metrics.grid(row=0, column=0, padx=16, pady=(14, 6), sticky="ew")
        for i in range(4):
            metrics.grid_columnconfigure(i, weight=1)

        self.metric_widgets: list[dict] = []
        for i, (title, val) in enumerate([
            ("Время расчёта", "—"),
            ("max(C) финал",  "—"),
            ("Масса финал",   "—"),
            ("Снимков",       "—"),
        ]):
            card = ctk.CTkFrame(metrics, fg_color=CLR_CARD, corner_radius=10)
            card.grid(row=0, column=i, padx=6, sticky="ew")
            lbl_t = ctk.CTkLabel(card, text=title, font=FONT_SMALL,
                                 text_color="#aaaaaa")
            lbl_t.pack(pady=(8, 0))
            lbl_v = ctk.CTkLabel(card, text=val, font=FONT_METRIC,
                                 text_color=CLR_TEXT)
            lbl_v.pack(pady=(2, 10))
            self.metric_widgets.append({"title": lbl_t, "value": lbl_v})

        # Вкладки результатов
        self.tabs = ctk.CTkTabview(workspace, fg_color=CLR_SIDEBAR,
                                   corner_radius=10)
        self.tabs.grid(row=1, column=0, padx=16, pady=(0, 14), sticky="nsew")

        for name in ["🗺  Визуализация",
                     "📊  Временные ряды",
                     "📉  Профиль",
                     "✅  Валидация",
                     "🎬  Анимация"]:
            self.tabs.add(name)

        # Фреймы для matplotlib-канвасов
        self.frm_vis  = self._canvas_frame(self.tabs.tab("🗺  Визуализация"))
        self.frm_ts   = self._canvas_frame(self.tabs.tab("📊  Временные ряды"))
        self.frm_cs   = self._canvas_frame(self.tabs.tab("📉  Профиль"))
        self.frm_val  = self._canvas_frame(self.tabs.tab("✅  Валидация"))

        # Вкладка анимации: верхние элементы управления + канвас снизу
        anim_tab = self.tabs.tab("🎬  Анимация")
        anim_tab.grid_rowconfigure(1, weight=1)
        anim_tab.grid_columnconfigure(0, weight=1)

        self.frm_anim_ctrl = ctk.CTkFrame(anim_tab, fg_color=CLR_SIDEBAR,
                                           corner_radius=8, height=60)
        self.frm_anim_ctrl.grid(row=0, column=0, padx=8, pady=(8, 2), sticky="ew")
        self.frm_anim_ctrl.grid_propagate(False)

        self.frm_anim = ctk.CTkFrame(anim_tab, fg_color="#0d1b2a", corner_radius=8)
        self.frm_anim.grid(row=1, column=0, padx=8, pady=(2, 8), sticky="nsew")
        ctk.CTkLabel(self.frm_anim,
                     text="Результаты появятся здесь после запуска симуляции.",
                     font=FONT_LABEL, text_color="#555555"
                     ).place(relx=0.5, rely=0.5, anchor="center")

        # Кнопки экспорта внизу рабочей области
        exp = ctk.CTkFrame(workspace, fg_color="transparent")
        exp.grid(row=2, column=0, padx=16, pady=(0, 10))
        ctk.CTkButton(exp, text="💾  CSV", width=110,
                      command=self._export_csv,
                      fg_color=CLR_CARD, hover_color="#1a5276"
                      ).pack(side="left", padx=4)
        ctk.CTkButton(exp, text="🖼  PNG", width=100,
                      command=self._export_png,
                      fg_color=CLR_CARD, hover_color="#1a5276"
                      ).pack(side="left", padx=4)
        ctk.CTkButton(exp, text="🎞  GIF", width=100,
                      command=self._save_gif,
                      fg_color=CLR_CARD, hover_color="#1a5276"
                      ).pack(side="left", padx=4)
        ctk.CTkButton(exp, text="📐  Сходимость", width=140,
                      command=self._open_convergence_window,
                      fg_color="#1b4332", hover_color="#2d6a4f"
                      ).pack(side="left", padx=4)

    # ----------------------------------------------------------------
    # Вспомогательные строители виджетов
    # ----------------------------------------------------------------

    def _sec(self, parent, row, text):
        """Заголовок секции."""
        fr = ctk.CTkFrame(parent, fg_color="#0f3460", corner_radius=6,
                          height=28)
        fr.grid(row=row, column=0, padx=4, pady=(10, 2), sticky="ew")
        ctk.CTkLabel(fr, text=f"  {text}", font=FONT_HEADER,
                     text_color="#90caf9").pack(side="left", pady=3)

    def _slider_row(self, parent, row, label, lo, hi, val,
                    is_float=False) -> ctk.DoubleVar | ctk.IntVar:
        """Строка: метка + ползунок + отображение значения."""
        var = ctk.DoubleVar(value=float(val)) if is_float else ctk.IntVar(value=int(val))
        fr = ctk.CTkFrame(parent, fg_color="transparent")
        fr.grid(row=row, column=0, padx=8, pady=3, sticky="ew")
        fr.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(fr, text=label, font=FONT_LABEL,
                     text_color=CLR_TEXT, width=80,
                     anchor="w").grid(row=0, column=0, sticky="w")

        val_lbl = ctk.CTkLabel(fr, text=str(val), font=FONT_SMALL,
                               text_color="#90caf9", width=46, anchor="e")
        val_lbl.grid(row=0, column=2, padx=(4, 0))

        def _update(v):
            val_lbl.configure(text=f"{float(v):.0f}" if not is_float
                              else f"{float(v):.3f}")

        sl = ctk.CTkSlider(fr, from_=lo, to=hi, variable=var,
                           command=_update, number_of_steps=int((hi - lo) / (0.01 if is_float else 1)))
        sl.grid(row=0, column=1, padx=6, sticky="ew")
        return var

    def _entry_row(self, parent, row, label, default) -> ctk.StringVar:
        """Строка: метка + поле ввода."""
        var = ctk.StringVar(value=default)
        fr = ctk.CTkFrame(parent, fg_color="transparent")
        fr.grid(row=row, column=0, padx=8, pady=3, sticky="ew")
        fr.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(fr, text=label, font=FONT_LABEL,
                     text_color=CLR_TEXT, width=90,
                     anchor="w").grid(row=0, column=0, sticky="w")
        ctk.CTkEntry(fr, textvariable=var, font=FONT_LABEL,
                     height=28, width=100
                     ).grid(row=0, column=1, padx=(8, 0), sticky="ew")
        return var

    def _combo_row(self, parent, row, label, values) -> ctk.StringVar:
        """Строка: метка + выпадающий список."""
        var = ctk.StringVar(value=values[0])
        fr = ctk.CTkFrame(parent, fg_color="transparent")
        fr.grid(row=row, column=0, padx=8, pady=3, sticky="ew")
        fr.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(fr, text=label, font=FONT_LABEL,
                     text_color=CLR_TEXT, width=90,
                     anchor="w").grid(row=0, column=0, sticky="w")
        ctk.CTkComboBox(fr, values=values, variable=var,
                        font=FONT_LABEL, height=28, width=140
                        ).grid(row=0, column=1, padx=(8, 0), sticky="ew")
        return var

    def _canvas_frame(self, parent) -> ctk.CTkFrame:
        """Создать фрейм-контейнер для matplotlib-канваса."""
        fr = ctk.CTkFrame(parent, fg_color="#0d1b2a", corner_radius=8)
        fr.pack(fill="both", expand=True, padx=8, pady=8)
        # Заглушка при пустом состоянии
        ctk.CTkLabel(fr, text="Результаты появятся здесь после запуска симуляции.",
                     font=FONT_LABEL, text_color="#555555"
                     ).place(relx=0.5, rely=0.5, anchor="center")
        return fr

    # ----------------------------------------------------------------
    # Реакция на события
    # ----------------------------------------------------------------

    def _on_dims_change(self, val):
        """Показать/скрыть 3D-поля."""
        if val == "3D":
            self.frm_nz.grid(); self.frm_vz.grid(); self.frm_Dz.grid()
        else:
            self.frm_nz.grid_remove()
            self.frm_vz.grid_remove()
            self.frm_Dz.grid_remove()

    def _on_bctype_change(self, *args):
        """Показать/скрыть поле значения ГУ в зависимости от выбранного типа."""
        if self.var_bctype.get() == "neumann":
            self.frm_bc_val.grid_remove()
        else:
            self.frm_bc_val.grid()

    def _on_src_toggle(self):
        if self.var_src.get():
            self.frm_src.grid()
        else:
            self.frm_src.grid_remove()

    # ----------------------------------------------------------------
    # Сборка конфига из виджетов
    # ----------------------------------------------------------------

    def _build_config(self) -> dict:
        """Собрать словарь конфигурации из текущих значений виджетов."""
        dims = 2 if self.var_dims.get() == "2D" else 3

        def _f(var): return float(var.get())
        def _i(var): return int(var.get())

        # Граничные условия
        bc_type = self.var_bctype.get()
        try:
            bc_val = float(self.var_bc.get()) if bc_type == "dirichlet" else 0.0
        except ValueError:
            bc_val = 0.0

        def _make_bc_2d():
            if bc_type == "neumann":
                return {"type": "neumann"}
            return {"type": "dirichlet",
                    "left": bc_val, "right": bc_val,
                    "bottom": bc_val, "top": bc_val}

        def _make_bc_3d():
            if bc_type == "neumann":
                return {"type": "neumann"}
            return {"type": "dirichlet",
                    "x_min": bc_val, "x_max": bc_val,
                    "y_min": bc_val, "y_max": bc_val,
                    "z_min": bc_val, "z_max": bc_val}

        cfg: dict = {
            "simulation": {"dimensions": dims},
            "domain": {"x_min": 0.0, "x_max": 1.0,
                       "y_min": 0.0, "y_max": 1.0},
            "grid":   {"nx": _i(self.var_nx), "ny": _i(self.var_ny)},
            "time": {
                "t_start": 0.0, "t_end": _f(self.var_tend),
                "dt": _f(self.var_dt),
                "adaptive_dt": True, "cfl_target": 0.4,
            },
            "velocity": {
                "type": self.var_veltype.get(),
                "vx": _f(self.var_vx), "vy": _f(self.var_vy),
            },
            "diffusion": {"Dx": _f(self.var_Dx), "Dy": _f(self.var_Dy)},
            "reaction": {
                "decay_rate": float(self.var_decay.get()),
                "source": {
                    "enabled":   self.var_src.get(),
                    "type":      self.var_srctype.get(),
                    "x0": _f(self.var_src_x0), "y0": _f(self.var_src_y0),
                    "amplitude": _f(self.var_src_amp),
                    "sigma":     _f(self.var_src_sig),
                },
            },
            "initial_condition": {
                "type": self.var_ictype.get(),
                "x0": 0.5, "y0": 0.5, "z0": 0.5,
                "amplitude": 1.0,
                "sigma_x": float(self.var_icsig.get()),
                "sigma_y": float(self.var_icsig.get()),
                "sigma_z": float(self.var_icsig.get()),
            },
            "boundary_conditions": _make_bc_2d(),
            "advection_scheme": self.var_adv.get(),
            "output": {
                "output_dir": "data/output",
                "save_interval": 20,
                "save_csv": False, "save_plots": False,
                "plot_interval": 999,
            },
            "logging": {"level": "WARNING", "log_file": None},
        }

        if dims == 3:
            cfg["domain"].update({"z_min": 0.0, "z_max": 1.0})
            cfg["grid"]["nz"] = _i(self.var_nz)
            cfg["velocity"]["vz"] = _f(self.var_vz)
            cfg["diffusion"]["Dz"] = _f(self.var_Dz)
            cfg["reaction"]["source"]["z0"] = 0.5
            cfg["boundary_conditions"] = _make_bc_3d()

        return cfg

    # ----------------------------------------------------------------
    # Запуск симуляции
    # ----------------------------------------------------------------

    def _run(self, validate: bool = False):
        """Запустить симуляцию в отдельном потоке."""
        if self._sim_thread and self._sim_thread.is_alive():
            return  # уже работает

        try:
            config = self._build_config()
        except ValueError as e:
            messagebox.showerror("Ошибка параметров", str(e))
            return

        self.btn_run.configure(state="disabled", text="⏳  Расчёт...")
        self.btn_val.configure(state="disabled")
        self.progress.configure(mode="indeterminate")
        self.progress.start()
        self._set_status("Расчёт...")

        self._sim_thread = threading.Thread(
            target=self._worker, args=(config, validate), daemon=True
        )
        self._sim_thread.start()

    def _worker(self, config: dict, validate: bool):
        """Рабочий поток симуляции."""
        import time
        t0 = time.perf_counter()
        try:
            dims = config["simulation"]["dimensions"]
            solver = Solver2D(config) if dims == 2 else Solver3D(config)
            C_final, times, snapshots = solver.run()
            elapsed = time.perf_counter() - t0

            self.after(0, self._on_done, {
                "C_final":   C_final,
                "times":     times,
                "snapshots": snapshots,
                "solver":    solver,
                "config":    config,
                "dims":      dims,
                "elapsed":   elapsed,
                "validate":  validate,
            })
        except Exception as e:
            self.after(0, self._on_error, str(e))

    def _on_done(self, result: dict):
        """Вызывается из главного потока после завершения симуляции."""
        self._result = result
        self.btn_run.configure(state="normal", text="▶  Запустить")
        self.btn_val.configure(state="normal")
        self.progress.stop(); self.progress.set(0)
        self._set_status(f"Готово за {result['elapsed']:.2f} с")

        # Метрики
        C = result["C_final"]
        s = result["solver"]
        dV = s.dx * s.dy * getattr(s, "dz", 1.0)
        vals = [
            f"{result['elapsed']:.2f} с",
            f"{float(C.max()):.4f}",
            f"{float(np.sum(C)*dV):.3e}",
            str(len(result["snapshots"])),
        ]
        for w, v in zip(self.metric_widgets, vals):
            w["value"].configure(text=v)

        self._update_visualization(result)
        self._update_time_series(result)
        self._update_cross_section(result)
        self._update_validation(result)
        self._update_animation_tab(result)

    def _on_error(self, msg: str):
        self.btn_run.configure(state="normal", text="▶  Запустить")
        self.btn_val.configure(state="normal")
        self.progress.stop(); self.progress.set(0)
        self._set_status("Ошибка!")
        messagebox.showerror("Ошибка симуляции", msg)

    def _set_status(self, text: str):
        self.lbl_status.configure(text=text)

    # ----------------------------------------------------------------
    # Обновление вкладок
    # ----------------------------------------------------------------

    def _embed_fig(self, frame: ctk.CTkFrame, fig):
        """Вставить matplotlib-figure в CTkFrame."""
        for w in frame.winfo_children():
            w.destroy()
        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        self._canvases.append(canvas)

    def _update_visualization(self, res: dict):
        dims = res["dims"]
        C    = res["C_final"]
        s    = res["solver"]
        t    = res["times"][-1]

        plt.rcParams["axes.facecolor"]   = "#0d1b2a"
        plt.rcParams["figure.facecolor"] = "#0d1b2a"
        plt.rcParams["text.color"]       = CLR_TEXT
        plt.rcParams["axes.labelcolor"]  = CLR_TEXT
        plt.rcParams["xtick.color"]      = CLR_TEXT
        plt.rcParams["ytick.color"]      = CLR_TEXT

        if dims == 2:
            fig, ax = plt.subplots(figsize=(8, 5))
            im = ax.pcolormesh(s.y, s.x, C, cmap="hot_r",
                               shading="auto", vmin=0,
                               vmax=float(C.max()) or 1.0)
            fig.colorbar(im, ax=ax, label="C")
            ax.set_title(f"Концентрация C(x,y),  t = {t:.4f}",
                         color=CLR_TEXT)
            ax.set_xlabel("y"); ax.set_ylabel("x")
            # Поле скорости (по желанию)
            if self.var_show_vel.get():
                step = max(1, min(len(s.x), len(s.y)) // 10)
                ax.quiver(s.y[::step], s.x[::step],
                          s.Vy[::step, ::step], s.Vx[::step, ::step],
                          color="cyan", alpha=0.65)
        else:
            nz_mid = s.nz // 2
            fig, axes = plt.subplots(1, 3, figsize=(13, 4))
            vmax = float(C.max()) or 1.0
            for ax, data, xl, yl, title in [
                (axes[0], C[:, :, nz_mid], "y", "x",
                 f"xy  z={s.z[nz_mid]:.2f}"),
                (axes[1], C[:, s.ny//2, :], "z", "x",
                 f"xz  y={s.y[s.ny//2]:.2f}"),
                (axes[2], C[s.nx//2, :, :], "z", "y",
                 f"yz  x={s.x[s.nx//2]:.2f}"),
            ]:
                im = ax.pcolormesh(
                    s.y if xl=="y" else s.z,
                    s.x if yl=="x" else s.y,
                    data, cmap="hot_r", shading="auto",
                    vmin=0, vmax=vmax)
                ax.set_title(title, color=CLR_TEXT)
                ax.set_xlabel(xl); ax.set_ylabel(yl)
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            fig.suptitle(f"3D срезы,  t = {t:.4f}", color=CLR_TEXT)

        fig.tight_layout()
        self._embed_fig(self.frm_vis, fig)
        plt.close(fig)

    def _update_time_series(self, res: dict):
        s     = res["solver"]
        dV    = s.dx * s.dy * getattr(s, "dz", 1.0)
        times = res["times"]
        snaps = res["snapshots"]
        masses = [float(np.sum(C) * dV) for C in snaps]
        max_c  = [float(C.max()) for C in snaps]

        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
        a1.plot(times, masses, color="#42a5f5", linewidth=1.8, marker="o",
                markersize=3)
        a1.set_xlabel("t"); a1.set_ylabel("Суммарная масса")
        a1.set_title("Сохранение массы", color=CLR_TEXT)
        a2.plot(times, max_c, color=CLR_ACCENT, linewidth=1.8, marker="o",
                markersize=3)
        a2.set_xlabel("t"); a2.set_ylabel("max(C)")
        a2.set_title("Максимальная концентрация", color=CLR_TEXT)
        fig.tight_layout()
        self._embed_fig(self.frm_ts, fig)
        plt.close(fig)

    def _update_cross_section(self, res: dict):
        C  = res["C_final"]
        s  = res["solver"]
        t  = res["times"][-1]
        C2 = C if res["dims"] == 2 else C[:, :, s.nz // 2]

        idx = len(s.y) // 2
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(s.x, C2[:, idx], color="#42a5f5", linewidth=2,
                label=f"y = {s.y[idx]:.2f}")
        ax.set_xlabel("x"); ax.set_ylabel("C")
        ax.set_title(f"Профиль концентрации,  t = {t:.4f}", color=CLR_TEXT)
        ax.legend()
        fig.tight_layout()
        self._embed_fig(self.frm_cs, fig)
        plt.close(fig)

    def _update_validation(self, res: dict):
        if not res.get("validate", False):
            for w in self.frm_val.winfo_children():
                w.destroy()
            ctk.CTkLabel(
                self.frm_val,
                text='Нажмите "🔍 + Валидация" для сравнения с аналитикой.',
                font=FONT_LABEL, text_color="#555555",
            ).place(relx=0.5, rely=0.5, anchor="center")
            return

        dims = res["dims"]
        C    = res["C_final"]
        s    = res["solver"]
        t    = res["times"][-1]
        dom  = res["config"]["domain"]
        cx   = (dom["x_min"] + dom["x_max"]) / 2
        cy   = (dom["y_min"] + dom["y_max"]) / 2
        D    = float(res["config"]["diffusion"]["Dx"])
        sigma = float(res["config"]["initial_condition"].get("sigma_x", 0.08))
        vx_v = float(res["config"]["velocity"]["vx"])
        vy_v = float(res["config"]["velocity"]["vy"])

        if dims == 2:
            if abs(vx_v) < 1e-10 and abs(vy_v) < 1e-10:
                C_ana = gaussian_diffusion_2d(
                    s.X, s.Y, t, cx, cy, 1.0, sigma, D)
            else:
                C_ana = gaussian_advdiff_2d(
                    s.X, s.Y, t, cx, cy, 1.0, sigma, D, vx_v, vy_v)
        else:
            cz = (dom["z_min"] + dom["z_max"]) / 2
            C_ana = gaussian_diffusion_3d(
                s.X, s.Y, s.Z, t, cx, cy, cz, 1.0, sigma, D)

        r    = compute_errors(C, C_ana, t, s.dx, s.dy,
                              getattr(s, "dz", 1.0))
        err  = (C if dims == 2 else C[:, :, s.nz // 2]) - \
               (C_ana if dims == 2 else C_ana[:, :, s.nz // 2])
        C2n  = C if dims == 2 else C[:, :, s.nz // 2]
        C2a  = C_ana if dims == 2 else C_ana[:, :, s.nz // 2]
        vmax = max(float(C2a.max()), float(C2n.max())) or 1.0
        emax = float(np.abs(err).max()) or 1e-10

        fig = plt.figure(figsize=(13, 4))
        gs  = fig.add_gridspec(1, 4, width_ratios=[3, 3, 3, 2], wspace=0.4)

        for ax, data, title, cmap, lo, hi in [
            (fig.add_subplot(gs[0]), C2n, "Численное",   "hot_r",  0, vmax),
            (fig.add_subplot(gs[1]), C2a, "Аналитическое","hot_r", 0, vmax),
            (fig.add_subplot(gs[2]), err, "Разность",    "RdBu_r", -emax, emax),
        ]:
            im = ax.pcolormesh(s.y, s.x, data, cmap=cmap,
                               shading="auto", vmin=lo, vmax=hi)
            ax.set_title(title, color=CLR_TEXT)
            ax.set_xlabel("y"); ax.set_ylabel("x")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # Таблица метрик
        ax_t = fig.add_subplot(gs[3])
        ax_t.axis("off")
        rows = [
            ["L₂",     f"{r.l2_error:.3e}"],
            ["L₂ отн.",f"{r.l2_relative:.3e}"],
            ["L∞",     f"{r.linf_error:.3e}"],
            ["Δмасса", f"{r.mass_error_pct:.2f}%"],
        ]
        tbl = ax_t.table(cellText=rows, colLabels=["Метрика", "Значение"],
                         loc="center", cellLoc="center")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(10)
        tbl.scale(1.2, 1.8)
        for (row, col), cell in tbl.get_celld().items():
            cell.set_facecolor("#0d1b2a")
            cell.set_text_props(color=CLR_TEXT)
            cell.set_edgecolor("#333355")

        fig.suptitle(f"Валидация — t = {t:.4f}", color=CLR_TEXT, fontsize=12)
        self._embed_fig(self.frm_val, fig)
        plt.close(fig)

    # ----------------------------------------------------------------
    # Экспорт
    # ----------------------------------------------------------------

    def _export_csv(self):
        if self._result is None:
            messagebox.showinfo("Нет данных", "Сначала запустите симуляцию.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv")],
            title="Сохранить временной ряд",
            initialfile="time_series.csv",
        )
        if not path:
            return
        s     = self._result["solver"]
        dV    = s.dx * s.dy * getattr(s, "dz", 1.0)
        times = self._result["times"]
        snaps = self._result["snapshots"]
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["time", "total_mass", "max_C", "mean_C"])
            for t, C in zip(times, snaps):
                w.writerow([f"{t:.6e}",
                             f"{float(np.sum(C)*dV):.6e}",
                             f"{float(C.max()):.6e}",
                             f"{float(C.mean()):.6e}"])
        messagebox.showinfo("Готово", f"CSV сохранён:\n{path}")

    def _export_png(self):
        if self._result is None:
            messagebox.showinfo("Нет данных", "Сначала запустите симуляцию.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png")],
            title="Сохранить изображение",
            initialfile="result.png",
        )
        if not path:
            return
        res = self._result
        C   = res["C_final"]; s = res["solver"]; t = res["times"][-1]

        if res["dims"] == 2:
            fig, ax = plt.subplots(figsize=(8, 5))
            im = ax.pcolormesh(s.y, s.x, C, cmap="hot_r", shading="auto")
            fig.colorbar(im, ax=ax, label="C")
            ax.set_title(f"C(x,y),  t={t:.4f}")
            ax.set_xlabel("y"); ax.set_ylabel("x")
        else:
            fig, axes = plt.subplots(1, 3, figsize=(13, 4))
            nz_mid = s.nz // 2; vmax = float(C.max()) or 1.0
            for ax, data, xl, yl, title in [
                (axes[0], C[:,:,nz_mid], "y","x",f"xy z={s.z[nz_mid]:.2f}"),
                (axes[1], C[:,s.ny//2,:], "z","x",f"xz y={s.y[s.ny//2]:.2f}"),
                (axes[2], C[s.nx//2,:,:], "z","y",f"yz x={s.x[s.nx//2]:.2f}"),
            ]:
                im = ax.pcolormesh(
                    s.y if xl=="y" else s.z,
                    s.x if yl=="x" else s.y,
                    data, cmap="hot_r", shading="auto", vmin=0, vmax=vmax)
                ax.set_title(title); ax.set_xlabel(xl); ax.set_ylabel(yl)
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            fig.suptitle(f"3D срезы t={t:.4f}")

        fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        messagebox.showinfo("Готово", f"PNG сохранён:\n{path}")

    # ----------------------------------------------------------------
    # Анимация
    # ----------------------------------------------------------------

    def _update_animation_tab(self, res: dict):
        """Заполнить вкладку анимации слайдером и кнопками управления."""
        # Остановить текущую анимацию
        self._anim_playing = False
        if self._anim_after_id:
            self.after_cancel(self._anim_after_id)
            self._anim_after_id = None

        snaps  = res["snapshots"]
        times  = res["times"]
        s      = res["solver"]
        dims   = res["dims"]
        n_snap = len(snaps)

        if n_snap < 2:
            return  # нечего анимировать

        # ── Панель управления ──────────────────────────────────────────
        for w in self.frm_anim_ctrl.winfo_children():
            w.destroy()
        self.frm_anim_ctrl.grid_columnconfigure(1, weight=1)

        self.btn_play = ctk.CTkButton(
            self.frm_anim_ctrl, text="▶  Воспроизвести",
            width=150, font=FONT_LABEL, height=34,
            command=self._toggle_animation,
        )
        self.btn_play.grid(row=0, column=0, padx=8, pady=8)

        self.anim_slider = ctk.CTkSlider(
            self.frm_anim_ctrl, from_=0, to=n_snap - 1,
            number_of_steps=n_snap - 1,
            command=lambda v: self._show_anim_frame(int(round(float(v)))),
        )
        self.anim_slider.set(0)
        self.anim_slider.grid(row=0, column=1, padx=8, sticky="ew")

        self.lbl_anim_frame = ctk.CTkLabel(
            self.frm_anim_ctrl, text=f"1/{n_snap}",
            font=FONT_SMALL, text_color="#90caf9", width=60,
        )
        self.lbl_anim_frame.grid(row=0, column=2, padx=4)

        # FPS
        ctk.CTkLabel(self.frm_anim_ctrl, text="FPS:", font=FONT_SMALL,
                     text_color=CLR_TEXT).grid(row=0, column=3, padx=(8, 2))
        self.var_anim_fps = ctk.IntVar(value=10)
        fps_box = ctk.CTkComboBox(
            self.frm_anim_ctrl, values=["4", "8", "10", "15", "20", "30"],
            variable=self.var_anim_fps, width=70, font=FONT_SMALL,
        )
        fps_box.set("10")
        fps_box.grid(row=0, column=4, padx=4)

        # ── Канвас анимации ────────────────────────────────────────────
        for w in self.frm_anim.winfo_children():
            w.destroy()

        C0   = snaps[0]
        vmax = float(np.stack(snaps).max()) or 1.0

        if dims == 2:
            C_show = C0
            x_arr, y_arr = s.x, s.y
        else:
            C_show = C0[:, :, s.nz // 2]
            x_arr, y_arr = s.x, s.y

        fig_a, ax_a = plt.subplots(figsize=(8, 5))
        fig_a.patch.set_facecolor("#0d1b2a")
        ax_a.set_facecolor("#0d1b2a")

        self._anim_mesh = ax_a.pcolormesh(
            y_arr, x_arr, C_show,
            cmap="hot_r", shading="auto", vmin=0.0, vmax=vmax,
        )
        fig_a.colorbar(self._anim_mesh, ax=ax_a, label="C")
        self._anim_title_obj = ax_a.set_title(
            f"Кадр 1/{n_snap}  |  t = {times[0]:.4f}", color=CLR_TEXT)
        ax_a.set_xlabel("y"); ax_a.set_ylabel("x")
        ax_a.tick_params(colors=CLR_TEXT)
        for spine in ax_a.spines.values():
            spine.set_edgecolor("#444444")
        fig_a.tight_layout()

        self._anim_canvas = FigureCanvasTkAgg(fig_a, master=self.frm_anim)
        self._anim_canvas.draw()
        self._anim_canvas.get_tk_widget().pack(fill="both", expand=True)
        self._canvases.append(self._anim_canvas)
        plt.close(fig_a)

        # Сохраняем данные для дальнейшего воспроизведения
        self._anim_result = res
        self._anim_frame_idx = 0
        self._anim_dims = dims

    def _show_anim_frame(self, idx: int):
        """Обновить отображение кадра idx без перерисовки всей фигуры."""
        if self._anim_mesh is None or self._anim_canvas is None:
            return
        res    = getattr(self, "_anim_result", None)
        if res is None:
            return
        snaps  = res["snapshots"]
        times  = res["times"]
        idx    = max(0, min(idx, len(snaps) - 1))
        self._anim_frame_idx = idx

        C_f = snaps[idx]
        if self._anim_dims == 3:
            s = res["solver"]
            C_f = C_f[:, :, s.nz // 2]

        self._anim_mesh.set_array(C_f.ravel())
        n = len(snaps)
        self._anim_title_obj.set_text(
            f"Кадр {idx+1}/{n}  |  t = {times[idx]:.4f}")
        self._anim_canvas.draw_idle()

        if hasattr(self, "lbl_anim_frame"):
            self.lbl_anim_frame.configure(text=f"{idx+1}/{n}")
        if hasattr(self, "anim_slider"):
            self.anim_slider.set(idx)

    def _toggle_animation(self):
        """Переключить воспроизведение/паузу анимации."""
        self._anim_playing = not self._anim_playing
        if self._anim_playing:
            self.btn_play.configure(text="⏸  Пауза")
            self._anim_step()
        else:
            self.btn_play.configure(text="▶  Воспроизвести")
            if self._anim_after_id:
                self.after_cancel(self._anim_after_id)
                self._anim_after_id = None

    def _anim_step(self):
        """Один шаг воспроизведения анимации."""
        if not self._anim_playing:
            return
        res = getattr(self, "_anim_result", None)
        if res is None:
            return
        n = len(res["snapshots"])
        next_idx = (self._anim_frame_idx + 1) % n
        self._show_anim_frame(next_idx)

        try:
            fps = int(self.var_anim_fps.get())
        except (ValueError, AttributeError):
            fps = 10
        delay = max(30, 1000 // max(1, fps))
        self._anim_after_id = self.after(delay, self._anim_step)

    def _save_gif(self):
        """Экспортировать текущие снимки в GIF-анимацию."""
        if self._result is None:
            messagebox.showinfo("Нет данных", "Сначала запустите симуляцию.")
            return
        if self._result["dims"] != 2:
            messagebox.showinfo("Только 2D", "GIF-экспорт доступен только для 2D симуляций.")
            return

        path = filedialog.asksaveasfilename(
            defaultextension=".gif",
            filetypes=[("GIF", "*.gif")],
            title="Сохранить GIF-анимацию",
            initialfile="animation.gif",
        )
        if not path:
            return

        res  = self._result
        s    = res["solver"]
        try:
            fps = int(self.var_anim_fps.get())
        except (AttributeError, ValueError):
            fps = 10

        self._set_status("Создание GIF...")
        self.btn_run.configure(state="disabled")

        def _worker():
            try:
                make_animation_gif(
                    res["times"], res["snapshots"],
                    s.x, s.y, path, fps=fps,
                    Vx=s.Vx if self.var_show_vel.get() else None,
                    Vy=s.Vy if self.var_show_vel.get() else None,
                    show_velocity=self.var_show_vel.get(),
                )
                self.after(0, lambda: messagebox.showinfo(
                    "Готово", f"GIF сохранён:\n{path}"))
            except Exception as e:
                self.after(0, lambda: messagebox.showerror("Ошибка GIF", str(e)))
            finally:
                self.after(0, lambda: self.btn_run.configure(
                    state="normal", text="▶  Запустить"))
                self.after(0, lambda: self._set_status("Готов"))

        threading.Thread(target=_worker, daemon=True).start()

    # ----------------------------------------------------------------
    # Тест сходимости
    # ----------------------------------------------------------------

    def _open_convergence_window(self):
        """Открыть окно теста сходимости 2D диффузии."""
        top = ctk.CTkToplevel(self)
        top.title("Тест сходимости — 2D диффузия")
        top.geometry("720x560")
        top.configure(fg_color=CLR_BG)
        top.grab_set()

        ctk.CTkLabel(
            top, text="📐  Тест сходимости",
            font=FONT_TITLE, text_color=CLR_TEXT,
        ).pack(pady=(16, 4))

        info = ctk.CTkLabel(
            top,
            text="Чистая диффузия на сетках 8×8 → 16×16 → 32×32 → 64×64.\n"
                 "Сравнение с аналитическим решением Гаусса. Ожидаемый порядок: O(h²).",
            font=FONT_SMALL, text_color="#aaaaaa",
        )
        info.pack(pady=2)

        frm_plot = ctk.CTkFrame(top, fg_color="#0d1b2a", corner_radius=8)
        frm_plot.pack(fill="both", expand=True, padx=20, pady=(8, 4))
        ctk.CTkLabel(frm_plot,
                     text="Нажмите «Запустить» для начала расчёта.",
                     font=FONT_LABEL, text_color="#555555"
                     ).place(relx=0.5, rely=0.5, anchor="center")

        prog = ctk.CTkProgressBar(top, mode="indeterminate", height=6)
        prog.pack(fill="x", padx=20, pady=4)

        btn_start = ctk.CTkButton(
            top, text="▶  Запустить тест",
            font=FONT_HEADER, height=38,
            command=lambda: _run(),
        )
        btn_start.pack(pady=(4, 14))

        def _run():
            try:
                config = self._build_config()
            except Exception as e:
                messagebox.showerror("Ошибка параметров", str(e), parent=top)
                return

            # Принудительно 2D
            config["simulation"]["dimensions"] = 2

            btn_start.configure(state="disabled", text="⏳  Расчёт...")
            prog.configure(mode="indeterminate"); prog.start()

            def _worker():
                try:
                    results = convergence_study_2d(
                        Solver2D, config,
                        grid_sizes=(8, 16, 32, 64),
                        t_end=0.08,
                        sigma=0.12,
                    )
                    top.after(0, lambda: _show(results))
                except Exception as e:
                    top.after(0, lambda: messagebox.showerror(
                        "Ошибка", str(e), parent=top))
                    top.after(0, lambda: btn_start.configure(
                        state="normal", text="▶  Запустить тест"))
                    top.after(0, prog.stop)

            threading.Thread(target=_worker, daemon=True).start()

        def _show(results: list):
            prog.stop(); prog.set(0)
            btn_start.configure(state="normal", text="▶  Запустить тест")

            for w in frm_plot.winfo_children():
                w.destroy()

            ns   = [r["n"]    for r in results]
            hs   = [r["h"]    for r in results]
            l2s  = [r["l2"]   for r in results]
            linfs= [r["linf"] for r in results]

            fig, ax = plt.subplots(figsize=(7, 4.2))
            fig.patch.set_facecolor("#0d1b2a")
            ax.set_facecolor("#0d1b2a")

            ax.loglog(hs, l2s, "o-", color="#42a5f5",
                      linewidth=2, markersize=8, label="L₂")
            ax.loglog(hs, linfs, "s--", color=CLR_ACCENT,
                      linewidth=2, markersize=8, label="L∞")

            # Референсная линия O(h²)
            h0 = hs[0]; l0 = l2s[0]
            h_ref = np.array([hs[0], hs[-1]])
            ax.loglog(h_ref, l0 * (h_ref / h0) ** 2, ":",
                      color="#aaaaaa", linewidth=1.5, alpha=0.7, label="O(h²)")

            # Оценка порядка по L2
            if len(hs) >= 2:
                orders = [
                    np.log(l2s[i] / l2s[i-1]) / np.log(hs[i] / hs[i-1])
                    for i in range(1, len(hs))
                ]
                avg_order = float(np.mean(orders))
                ax.text(0.05, 0.08, f"Порядок L₂ ≈ {avg_order:.2f}",
                        transform=ax.transAxes, color=CLR_TEXT,
                        fontsize=11,
                        bbox=dict(boxstyle="round,pad=0.3",
                                  facecolor="#0f3460", alpha=0.8))

            # Подписи узлов
            for n_v, h_v, l2_v in zip(ns, hs, l2s):
                ax.annotate(f"n={n_v}", (h_v, l2_v),
                            textcoords="offset points", xytext=(6, 4),
                            color="#90caf9", fontsize=9)

            ax.set_xlabel("h (шаг сетки)", color=CLR_TEXT)
            ax.set_ylabel("Норма ошибки", color=CLR_TEXT)
            ax.set_title("Тест сходимости 2D (чистая диффузия)", color=CLR_TEXT)
            ax.legend(facecolor="#0d1b2a", labelcolor=CLR_TEXT,
                      edgecolor="#333355")
            ax.tick_params(colors=CLR_TEXT)
            for spine in ax.spines.values():
                spine.set_edgecolor("#333355")
            ax.grid(True, which="both", alpha=0.2, color="#444466")
            fig.tight_layout()

            canvas_conv = FigureCanvasTkAgg(fig, master=frm_plot)
            canvas_conv.draw()
            canvas_conv.get_tk_widget().pack(fill="both", expand=True)
            plt.close(fig)


# ==================================================================
# Точка входа
# ==================================================================

def main():
    app = ImpurityApp()
    app.mainloop()


if __name__ == "__main__":
    main()
