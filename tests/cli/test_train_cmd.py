from __future__ import annotations

import pytest

from mlsnake.cli.train_cmd import run


def test_train_help_exits_without_running_training(monkeypatch) -> None:
    called = {"run_training": False}

    def _fake_run_training(*_args, **_kwargs) -> None:
        called["run_training"] = True

    monkeypatch.setattr("mlsnake.cli.train_cmd.run_training", _fake_run_training)

    with pytest.raises(SystemExit) as exc_info:
        run(["--help"])

    assert exc_info.value.code == 0
    assert called["run_training"] is False
