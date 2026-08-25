"""Environment and YAML config parsing."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Dict, Mapping

from .schema import SnakeConfig
from .validator import ensure_valid_config


DEFAULT_CONFIG_PATH = "configs/snake_env_default.yaml"
FALLBACK_CONFIG_PATH = "snake_env_config.yaml"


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


def parse_config(config: Mapping[str, Any] | SnakeConfig | Any) -> SnakeConfig:
    """Validate and convert config input into the typed config contract."""

    if isinstance(config, SnakeConfig):
        return config

    raw: Mapping[str, Any]
    if isinstance(config, Mapping):
        raw = config
    elif hasattr(config, "__dict__"):
        raw = dict(config.__dict__)
    else:
        raise TypeError("config must be a mapping, typed config, or object with __dict__")

    ensure_valid_config(raw)
    return SnakeConfig.from_mapping(raw)


def _default_config_dict() -> Dict[str, Any]:
    """Parse the committed mainline config to serve as a merge baseline.

    Keys omitted by a target YAML inherit the mainline values here instead of
    the schema dataclass defaults, which are still tuned for the older
    Dueling-DQN family. A missing base file degrades to ``{}`` (legacy
    behaviour: the target YAML is used as-is).
    """

    base_path = Path(__file__).resolve().parents[2] / DEFAULT_CONFIG_PATH
    if not base_path.is_file():
        return {}
    return read_simple_yaml(str(base_path))


def load_config(path: str) -> SnakeConfig:
    """Read, validate, and type a flat project config file."""

    base = _default_config_dict()
    overrides = read_simple_yaml(path)
    return parse_config({**base, **overrides})
