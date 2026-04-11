"""Thin wrapper for comparing experiment artifact directories."""

from __future__ import annotations

import argparse
import sys

from mlsnake.analysis.compare import generate_experiment_comparison


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare multiple training/evaluation artifact directories."
    )
    parser.add_argument(
        "experiment_dirs",
        nargs="+",
        help="Directories that contain training_stats.json and optional eval_summary.json.",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="experiment_comparison.md",
        help="Path to the generated Markdown report.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    output_path = generate_experiment_comparison(args.experiment_dirs, args.output)
    print(f"Comparison report saved to: {output_path}")


if __name__ == "__main__":
    main()
