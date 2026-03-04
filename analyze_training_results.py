#!/usr/bin/env python3
"""Backward-compatible entrypoint for training-result analysis."""

from __future__ import annotations

import sys

from mlsnake.cli.main import main

if __name__ == "__main__":
    main(["analyze"] + sys.argv[1:], script_file=__file__)
