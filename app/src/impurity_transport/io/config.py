"""JSON configuration loader and validator."""

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Required top-level keys for every config
_REQUIRED_KEYS = {
    "simulation", "domain", "grid", "time",
    "velocity", "diffusion", "reaction",
    "initial_condition", "boundary_conditions", "output",
}

# Required keys per section, keyed by dimensions
_REQUIRED_DOMAIN_KEYS_2D = {"x_min", "x_max", "y_min", "y_max"}
_REQUIRED_DOMAIN_KEYS_3D = _REQUIRED_DOMAIN_KEYS_2D | {"z_min", "z_max"}

_REQUIRED_GRID_KEYS_2D = {"nx", "ny"}
_REQUIRED_GRID_KEYS_3D = _REQUIRED_GRID_KEYS_2D | {"nz"}

_REQUIRED_TIME_KEYS = {"t_start", "t_end", "dt"}

_REQUIRED_VELOCITY_KEYS_2D = {"type", "vx", "vy"}
_REQUIRED_VELOCITY_KEYS_3D = _REQUIRED_VELOCITY_KEYS_2D | {"vz"}

_REQUIRED_DIFFUSION_KEYS_2D = {"Dx", "Dy"}
_REQUIRED_DIFFUSION_KEYS_3D = _REQUIRED_DIFFUSION_KEYS_2D | {"Dz"}

_VALID_VELOCITY_TYPES = {"uniform", "poiseuille"}
_VALID_IC_TYPES = {"gaussian", "uniform", "zero", "step"}
_VALID_ADVECTION_SCHEMES = {"upwind", "lax_wendroff"}
_VALID_BC_TYPES = {"dirichlet", "neumann"}
_VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


def load_config(path: str | Path) -> dict[str, Any]:
    """Load and validate a simulation config from a JSON file.

    Args:
        path: Path to the JSON config file.

    Returns:
        Validated configuration dictionary with defaults filled in.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If required fields are missing or values are invalid.
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)

    logger.info("Loaded config from %s", config_path)

    _validate(config)
    config = _apply_defaults(config)

    logger.debug("Config validated and defaults applied.")
    return config


def _validate(config: dict[str, Any]) -> None:
    """Run all validation checks on the raw config dict."""
    _check_required_keys(config, _REQUIRED_KEYS, section_name="root")

    dims = config["simulation"].get("dimensions")
    if dims not in (2, 3):
        raise ValueError(f"simulation.dimensions must be 2 or 3, got: {dims}")

    if dims == 2:
        _check_required_keys(config["domain"], _REQUIRED_DOMAIN_KEYS_2D, "domain")
        _check_required_keys(config["grid"], _REQUIRED_GRID_KEYS_2D, "grid")
        _check_required_keys(config["velocity"], _REQUIRED_VELOCITY_KEYS_2D, "velocity")
        _check_required_keys(config["diffusion"], _REQUIRED_DIFFUSION_KEYS_2D, "diffusion")
    else:
        _check_required_keys(config["domain"], _REQUIRED_DOMAIN_KEYS_3D, "domain")
        _check_required_keys(config["grid"], _REQUIRED_GRID_KEYS_3D, "grid")
        _check_required_keys(config["velocity"], _REQUIRED_VELOCITY_KEYS_3D, "velocity")
        _check_required_keys(config["diffusion"], _REQUIRED_DIFFUSION_KEYS_3D, "diffusion")

    _check_required_keys(config["time"], _REQUIRED_TIME_KEYS, "time")

    _validate_positive_grid(config["grid"], dims)
    _validate_domain_ordering(config["domain"], dims)
    _validate_positive_time(config["time"])
    _validate_enum(config["velocity"]["type"], _VALID_VELOCITY_TYPES, "velocity.type")
    _validate_enum(
        config["initial_condition"].get("type", "gaussian"),
        _VALID_IC_TYPES,
        "initial_condition.type",
    )
    _validate_enum(
        config.get("advection_scheme", "upwind"),
        _VALID_ADVECTION_SCHEMES,
        "advection_scheme",
    )
    _validate_enum(
        config["boundary_conditions"].get("type", "dirichlet"),
        _VALID_BC_TYPES,
        "boundary_conditions.type",
    )

    decay = config["reaction"].get("decay_rate", 0.0)
    if decay < 0:
        raise ValueError(f"reaction.decay_rate must be >= 0, got: {decay}")


def _apply_defaults(config: dict[str, Any]) -> dict[str, Any]:
    """Fill optional fields with sensible defaults."""
    config.setdefault("advection_scheme", "upwind")

    time = config["time"]
    time.setdefault("adaptive_dt", True)
    time.setdefault("cfl_target", 0.4)

    reaction = config["reaction"]
    reaction.setdefault("decay_rate", 0.0)
    source = reaction.setdefault("source", {})
    source.setdefault("enabled", False)

    output = config["output"]
    output.setdefault("save_interval", 10)
    output.setdefault("save_csv", True)
    output.setdefault("save_plots", True)
    output.setdefault("plot_interval", 50)

    config.setdefault("logging", {})
    config["logging"].setdefault("level", "INFO")
    config["logging"].setdefault("log_file", None)

    return config


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _check_required_keys(
    section: dict[str, Any], required: set[str], section_name: str
) -> None:
    missing = required - set(section.keys())
    if missing:
        raise ValueError(
            f"Missing required keys in '{section_name}': {sorted(missing)}"
        )


def _validate_positive_grid(grid: dict[str, Any], dims: int) -> None:
    keys = ["nx", "ny"] if dims == 2 else ["nx", "ny", "nz"]
    for k in keys:
        if grid[k] < 2:
            raise ValueError(f"grid.{k} must be >= 2, got: {grid[k]}")


def _validate_domain_ordering(domain: dict[str, Any], dims: int) -> None:
    pairs = [("x_min", "x_max"), ("y_min", "y_max")]
    if dims == 3:
        pairs.append(("z_min", "z_max"))
    for lo, hi in pairs:
        if domain[lo] >= domain[hi]:
            raise ValueError(
                f"domain.{lo} ({domain[lo]}) must be < domain.{hi} ({domain[hi]})"
            )


def _validate_positive_time(time: dict[str, Any]) -> None:
    if time["dt"] <= 0:
        raise ValueError(f"time.dt must be > 0, got: {time['dt']}")
    if time["t_start"] >= time["t_end"]:
        raise ValueError(
            f"time.t_start ({time['t_start']}) must be < time.t_end ({time['t_end']})"
        )


def _validate_enum(value: str, valid: set[str], field: str) -> None:
    if value not in valid:
        raise ValueError(
            f"'{field}' must be one of {sorted(valid)}, got: '{value}'"
        )
