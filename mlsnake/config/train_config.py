"""Training config path resolution utilities."""

from __future__ import annotations

import os
from typing import Mapping

from .env_config import DEFAULT_CONFIG_PATH, FALLBACK_CONFIG_PATH


def resolve_train_config_path(argv: list[str]) -> str:
    """Resolve training config path using env, then project root defaults, then argv.

    Priority: SNAKE_CONFIG env > project_root/configs/snake_env_default.yaml
    > project_root/snake_env_config.yaml > argv[1] if existing file.
    """
    from mlsnake.utils.paths import get_project_root

    env_path = os.environ.get("SNAKE_CONFIG")
    if env_path and os.path.isfile(env_path):
        return env_path

    try:
        root = get_project_root()
    except RuntimeError:
        root = None

    if root is not None:
        default_path = root / DEFAULT_CONFIG_PATH
        if default_path.exists():
            return str(default_path)
        fallback_path = root / FALLBACK_CONFIG_PATH
        if fallback_path.exists():
            return str(fallback_path)

    if len(argv) > 1 and os.path.isfile(argv[1]):
        return argv[1]

    if root is not None:
        return str(root / DEFAULT_CONFIG_PATH)
    return DEFAULT_CONFIG_PATH


def resolve_script_path(script_file: str | None, path_value: str) -> str:
    """Resolve relative paths against project root, with script_file fallback."""
    from mlsnake.utils.paths import get_project_root

    if os.path.isabs(path_value):
        return path_value

    try:
        root = get_project_root()
        return os.path.abspath(os.path.join(root, path_value))
    except RuntimeError:
        pass

    if script_file:
        script_dir = os.path.dirname(os.path.abspath(script_file))
        return os.path.abspath(os.path.join(script_dir, path_value))

    return os.path.abspath(path_value)


def resolve_model_path(config: Mapping, script_file: str | None) -> str:
    """Derive model_dir/snake_dqn.pth from config."""
    raw_model_dir = str(config.get("model_dir", "./models/snake_dqn/"))
    model_dir = resolve_script_path(script_file, raw_model_dir)
    return os.path.join(model_dir, "snake_dqn.pth")


def default_food_curve_path(script_file: str | None) -> str:
    """Provide a stable default path for training food-curve PNG."""
    return resolve_script_path(script_file, "food_curve.png")
