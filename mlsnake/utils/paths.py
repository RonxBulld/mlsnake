"""Project root path resolution.

Resolves the MLSnake project root from this module's location.
Used by config resolution, analysis, and CLI to avoid cwd-dependent paths.
"""

from pathlib import Path


def get_project_root() -> Path:
    """Return the MLSnake project root directory.

    Uses this file (mlsnake/utils/paths.py) as anchor:
    mlsnake/utils/paths.py -> mlsnake/utils -> mlsnake -> project root.

    Raises:
        RuntimeError: If project root cannot be validated (pyproject.toml
            or configs/ directory not found).
    """
    this_file = Path(__file__).resolve()
    root = this_file.parent.parent.parent
    if (root / "pyproject.toml").exists():
        return root
    if (root / "configs").is_dir():
        return root
    raise RuntimeError(
        f"Project root validation failed: expected pyproject.toml or configs/ "
        f"in {root}. Ensure you run from the MLSnake repo root or install "
        "the package."
    )
