"""Интерфейс командной строки (CLI) для запуска симуляции.

Использование
-------------
Запуск 2D симуляции:
    python -m impurity_transport.cli --config configs/default_2d.json

Запуск 3D симуляции:
    python -m impurity_transport.cli --config configs/default_3d.json

С валидацией:
    python -m impurity_transport.cli --config configs/default_2d.json --validate

Без сохранения графиков:
    python -m impurity_transport.cli --config configs/default_2d.json --no-plots
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np


def _setup_logging(level: str, log_file: str | None) -> None:
    """Настроить логирование."""
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )


def _run_2d(config: dict, args: argparse.Namespace) -> None:
    """Запустить 2D симуляцию."""
    from impurity_transport.solver.solver_2d import Solver2D
    from impurity_transport.io.output import save_snapshot_2d, save_time_series_2d
    from impurity_transport.visualization.plots_2d import (
        plot_heatmap, plot_time_evolution, plot_time_series, plot_validation,
    )
    from impurity_transport.validation.analytical import (
        validate_2d_diffusion, validate_2d_advdiff, print_validation_report,
    )

    logger = logging.getLogger("cli.2d")
    output_dir = Path(config["output"]["output_dir"])

    logger.info("=== Запуск 2D симуляции ===")
    solver = Solver2D(config)

    t0 = time.perf_counter()
    C_final, times, snapshots = solver.run()
    elapsed = time.perf_counter() - t0
    logger.info("Симуляция завершена за %.2f с", elapsed)

    # Сохранение CSV
    if config["output"].get("save_csv", True):
        save_interval = int(config["output"].get("save_interval", 10))
        for k, (t, C) in enumerate(zip(times, snapshots)):
            if k % max(1, len(times) // 10) == 0 or k == len(times) - 1:
                save_snapshot_2d(C, solver.x, solver.y, t, output_dir, k)
        save_time_series_2d(times, snapshots, solver.x, solver.y, output_dir)
        logger.info("CSV сохранены в %s", output_dir)

    # Построение графиков
    if not args.no_plots and config["output"].get("save_plots", True):
        plots_dir = output_dir / "plots"
        plot_time_evolution(
            times, snapshots, solver.x, solver.y,
            n_frames=6,
            save_path=plots_dir / "time_evolution_2d.png",
        )
        plot_heatmap(
            C_final, solver.x, solver.y, times[-1],
            title="Финальное поле",
            save_path=plots_dir / "final_2d.png",
        )
        plot_time_series(
            times, snapshots, solver.x, solver.y,
            save_path=plots_dir / "time_series_2d.png",
        )
        logger.info("Графики сохранены в %s", plots_dir)

    # Валидация
    if args.validate:
        logger.info("=== Валидация: чистая диффузия ===")
        t_end = float(config["time"]["t_end"])
        results_diff = validate_2d_diffusion(
            Solver2D, config, sigma=0.08, val_times=[t_end * 0.5, t_end]
        )
        print_validation_report(results_diff)

        vx = float(config["velocity"]["vx"])
        vy = float(config["velocity"]["vy"])
        if abs(vx) > 0 or abs(vy) > 0:
            logger.info("=== Валидация: адвекция-диффузия ===")
            results_adv = validate_2d_advdiff(
                Solver2D, config, sigma=0.08, val_times=[t_end]
            )
            print_validation_report(results_adv)

            # График валидации
            if not args.no_plots:
                from impurity_transport.validation.analytical import gaussian_advdiff_2d
                dom = config["domain"]
                cx = (dom["x_min"] + dom["x_max"]) / 2.0
                cy = (dom["y_min"] + dom["y_max"]) / 2.0
                D  = float(config["diffusion"]["Dx"])
                C_ana = gaussian_advdiff_2d(
                    solver.X, solver.Y, t_end, cx, cy, 1.0, 0.08, D, vx, vy
                )
                plots_dir = output_dir / "plots"
                plot_validation(
                    C_final, C_ana, solver.x, solver.y, t_end,
                    save_path=plots_dir / "validation_2d.png",
                )


def _run_3d(config: dict, args: argparse.Namespace) -> None:
    """Запустить 3D симуляцию."""
    from impurity_transport.solver.solver_3d import Solver3D
    from impurity_transport.io.output import save_time_series_3d
    from impurity_transport.visualization.plots_3d import (
        plot_slices, plot_slice_sequence, plot_time_series_3d,
    )

    logger = logging.getLogger("cli.3d")
    output_dir = Path(config["output"]["output_dir"])

    logger.info("=== Запуск 3D симуляции ===")
    solver = Solver3D(config)

    t0 = time.perf_counter()
    C_final, times, snapshots = solver.run()
    elapsed = time.perf_counter() - t0
    logger.info("3D симуляция завершена за %.2f с", elapsed)

    # Сохранение CSV (только временные ряды — полные 3D снимки большие)
    if config["output"].get("save_csv", True):
        save_time_series_3d(
            times, snapshots, solver.x, solver.y, solver.z, output_dir
        )
        logger.info("CSV временной ряд сохранён в %s", output_dir)

    # Построение графиков
    if not args.no_plots and config["output"].get("save_plots", True):
        plots_dir = output_dir / "plots"
        plot_slices(
            C_final, solver.x, solver.y, solver.z, times[-1],
            save_path=plots_dir / "slices_final_3d.png",
        )
        plot_slice_sequence(
            times, snapshots, solver.x, solver.y, solver.z,
            slice_axis="z", n_frames=6,
            save_path=plots_dir / "slice_sequence_3d.png",
        )
        plot_time_series_3d(
            times, snapshots, solver.x, solver.y, solver.z,
            save_path=plots_dir / "time_series_3d.png",
        )
        logger.info("3D графики сохранены в %s", plots_dir)

    # Валидация 3D
    if args.validate:
        from impurity_transport.validation.analytical import (
            gaussian_diffusion_3d, compute_errors, print_validation_report,
        )
        dom    = config["domain"]
        cx     = (dom["x_min"] + dom["x_max"]) / 2.0
        cy     = (dom["y_min"] + dom["y_max"]) / 2.0
        cz     = (dom["z_min"] + dom["z_max"]) / 2.0
        D      = float(config["diffusion"]["Dx"])
        sigma  = 0.08
        t_end  = times[-1]

        C_ana = gaussian_diffusion_3d(
            solver.X, solver.Y, solver.Z,
            t_end, cx, cy, cz, 1.0, sigma, D
        )
        dx = solver.dx; dy = solver.dy; dz = solver.dz
        result = compute_errors(C_final, C_ana, t_end, dx, dy, dz)
        print_validation_report([result])

        if not args.no_plots:
            from impurity_transport.visualization.plots_3d import plot_validation_3d
            plots_dir = output_dir / "plots"
            plot_validation_3d(
                C_final, C_ana, solver.x, solver.y, solver.z, t_end,
                save_path=plots_dir / "validation_3d.png",
            )


def build_parser() -> argparse.ArgumentParser:
    """Создать и вернуть парсер аргументов командной строки."""
    parser = argparse.ArgumentParser(
        prog="impurity-transport",
        description="Моделирование переноса примесей в сплошных средах (2D/3D).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", "-c",
        required=True,
        help="Путь к JSON-файлу конфигурации (например: configs/default_2d.json)",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        default=False,
        help="Запустить валидацию против аналитического решения",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        default=False,
        help="Не сохранять графики (только вычисления и CSV)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Переопределить output_dir из конфига",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Точка входа CLI.

    Args:
        argv: Аргументы командной строки. None → sys.argv.

    Returns:
        Код возврата (0 — успех, 1 — ошибка).
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    # Загружаем конфиг
    try:
        from impurity_transport.io.config import load_config
        config = load_config(args.config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ОШИБКА] {exc}", file=sys.stderr)
        return 1

    # Переопределяем output_dir если задан
    if args.output_dir:
        config["output"]["output_dir"] = args.output_dir

    # Настройка логирования
    log_cfg = config.get("logging", {})
    _setup_logging(
        level=log_cfg.get("level", "INFO"),
        log_file=log_cfg.get("log_file"),
    )

    dims = int(config["simulation"]["dimensions"])

    try:
        if dims == 2:
            _run_2d(config, args)
        else:
            _run_3d(config, args)
    except Exception as exc:
        logging.getLogger("cli").exception("Ошибка симуляции: %s", exc)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
