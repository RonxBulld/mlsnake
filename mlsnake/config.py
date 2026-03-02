"""Config and path utilities shared by training/evaluation pipelines."""

from __future__ import annotations

import ast
import os
from argparse import Namespace
from typing import Any, Dict, Mapping


def read_simple_yaml(path: str) -> Dict[str, Any]:
    """Parse a flat YAML-like config without external dependencies.

    Supported syntax: ``key: value`` and ``key: [list]``.
    This keeps the repo lightweight while matching existing config style.
    """

    data: Dict[str, Any] = {}
    with open(path, "r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue

            key, val = line.split(":", 1)
            key = key.strip()
            val = val.strip()

            if not val or val.startswith("#"):
                continue
            if "#" in val:
                val = val.split("#", 1)[0].strip()

            parsed = _parse_scalar_or_list(val)
            data[key] = parsed

    return data


def _parse_scalar_or_list(raw: str) -> Any:
    if raw.startswith("[") and raw.endswith("]"):
        try:
            return ast.literal_eval(raw)
        except Exception:
            return raw

    if (raw.startswith('"') and raw.endswith('"')) or (
        raw.startswith("'") and raw.endswith("'")
    ):
        return raw[1:-1]

    lower = raw.lower()
    if lower in ("true", "false"):
        return lower == "true"

    try:
        if "." in raw:
            return float(raw)
        return int(raw)
    except Exception:
        return raw


def to_namespace(config: Mapping[str, Any]) -> Namespace:
    """Convert dict-like config to argparse Namespace for compatibility."""

    return Namespace(**dict(config))


def resolve_train_config_path(argv: list[str]) -> str:
    """Resolve training config path using CLI override, then env, then default.

    Backward-compatible behavior: only use argv[1] if it is an existing file.
    """

    cfg_path = os.environ.get("SNAKE_CONFIG", "snake_env_config.yaml")
    if len(argv) > 1 and os.path.isfile(argv[1]):
        cfg_path = argv[1]
    return cfg_path


def resolve_script_path(script_file: str, path_value: str) -> str:
    """Resolve relative paths against the script location for stable outputs."""

    script_dir = os.path.dirname(os.path.abspath(script_file))
    if os.path.isabs(path_value):
        return path_value
    return os.path.abspath(os.path.join(script_dir, path_value))


def resolve_model_path(config: Mapping[str, Any], script_file: str) -> str:
    """Derive ``model_dir/snake_dqn.pth`` from config, relative to script file."""

    raw_model_dir = str(config.get("model_dir", "./models/snake_dqn/"))
    model_dir = resolve_script_path(script_file, raw_model_dir)
    return os.path.join(model_dir, "snake_dqn.pth")


def default_food_curve_path(script_file: str) -> str:
    """Provide a stable default path for training food-curve PNG."""

    return resolve_script_path(script_file, "food_curve.png")
