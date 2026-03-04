"""Evaluation entrypoint (thin wrapper)."""

from __future__ import annotations

import sys

from mlsnake.cli.main import main

if __name__ == "__main__":
    main(["eval"] + sys.argv[1:], script_file=__file__)
