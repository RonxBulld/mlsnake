"""Guardrails for the internal typed-config rollout."""

from __future__ import annotations

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]

TYPED_CONFIG_MODULES = [
    "mlsnake/agents/dqn_agent.py",
    "mlsnake/agents/factory.py",
    "mlsnake/agents/qrdqn_agent.py",
    "mlsnake/env/reward_shaper.py",
    "mlsnake/env/snake_env.py",
    "mlsnake/training/loop.py",
    "mlsnake/training/runners/single.py",
    "mlsnake/training/runners/vector.py",
    "mlsnake/training/pipeline.py",
    "mlsnake/evaluation/pipeline.py",
    "mlsnake/analysis/report.py",
    "mlsnake/utils/logging.py",
    "mlsnake/utils/runtime.py",
    "mlsnake/visualization/preview.py",
    "mlsnake/visualization/tui.py",
]

FORBIDDEN_SNIPPETS = (
    "parse_config(",
    'getattr(config, "',
    'getattr(self.config, "',
    'getattr(env_config, "',
    'config.get("',
    "SimpleNamespace(",
    "Namespace(",
)


def test_internal_modules_do_not_fall_back_to_flat_config_access() -> None:
    violations: list[str] = []
    for rel_path in TYPED_CONFIG_MODULES:
        path = REPO_ROOT / rel_path
        text = path.read_text(encoding="utf-8")
        found = [snippet for snippet in FORBIDDEN_SNIPPETS if snippet in text]
        if found:
            violations.append(f"{rel_path}: {', '.join(found)}")

    assert not violations, "Typed-config rollout regressed:\n" + "\n".join(violations)
