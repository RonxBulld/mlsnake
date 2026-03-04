"""Environment and YAML config parsing."""

from __future__ import annotations

import ast
from argparse import Namespace
from typing import Any, Dict, Mapping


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


def to_namespace(config: Mapping[str, Any]) -> Namespace:
    """Convert dict-like config to argparse Namespace for compatibility."""

    return Namespace(**dict(config))
