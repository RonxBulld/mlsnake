"""Architecture guardrails for package dependency direction."""

from __future__ import annotations

import ast
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = REPO_ROOT / "mlsnake"


def _internal_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imports: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("mlsnake."):
                    imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.startswith("mlsnake."):
                imports.add(node.module)
    return imports


def _python_files(package_name: str) -> list[Path]:
    return sorted(
        path
        for path in (PACKAGE_ROOT / package_name).rglob("*.py")
        if "__pycache__" not in path.parts
    )


def test_agents_package_does_not_depend_on_env_or_training():
    violations: list[str] = []
    for path in _python_files("agents"):
        internal_imports = _internal_imports(path)
        forbidden = sorted(
            name
            for name in internal_imports
            if name.startswith("mlsnake.env") or name.startswith("mlsnake.training")
        )
        if forbidden:
            rel_path = path.relative_to(REPO_ROOT)
            violations.append(f"{rel_path}: {', '.join(forbidden)}")

    assert not violations, "Agents package boundary violated:\n" + "\n".join(violations)


def test_env_package_does_not_depend_on_config_behavior():
    violations: list[str] = []
    for path in _python_files("env"):
        internal_imports = _internal_imports(path)
        forbidden = sorted(name for name in internal_imports if name.startswith("mlsnake.config"))
        if forbidden:
            rel_path = path.relative_to(REPO_ROOT)
            violations.append(f"{rel_path}: {', '.join(forbidden)}")

    assert not violations, "Env package boundary violated:\n" + "\n".join(violations)


def test_core_package_stays_side_effect_free_of_project_layers():
    violations: list[str] = []
    for path in _python_files("core"):
        internal_imports = _internal_imports(path)
        forbidden = sorted(name for name in internal_imports if not name.startswith("mlsnake.core"))
        if forbidden:
            rel_path = path.relative_to(REPO_ROOT)
            violations.append(f"{rel_path}: {', '.join(forbidden)}")

    assert not violations, "Core package boundary violated:\n" + "\n".join(violations)
