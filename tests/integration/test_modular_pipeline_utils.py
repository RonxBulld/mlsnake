import os

from mlsnake.config import load_config, read_simple_yaml, resolve_model_path, resolve_train_config_path


def test_read_simple_yaml_parses_scalars_and_lists(tmp_path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "\n".join(
            [
                "# comment",
                "seed: 7",
                "learning_rate: 0.001",
                "render: false",
                "filters: [8, 16, 32]",
                "project_name: \"demo\"",
            ]
        ),
        encoding="utf-8",
    )

    data = read_simple_yaml(str(cfg))
    assert data["seed"] == 7
    assert data["learning_rate"] == 0.001
    assert data["render"] is False
    assert data["filters"] == [8, 16, 32]
    assert data["project_name"] == "demo"


def test_resolve_train_config_path_prefers_snake_config_env(tmp_path, monkeypatch):
    """SNAKE_CONFIG env has highest priority per plan."""
    env_cfg = tmp_path / "env.yaml"
    cli_cfg = tmp_path / "cli.yaml"
    env_cfg.write_text("seed: 1\n", encoding="utf-8")
    cli_cfg.write_text("seed: 2\n", encoding="utf-8")

    monkeypatch.setenv("SNAKE_CONFIG", str(env_cfg))
    resolved = resolve_train_config_path(["train_snake_dqn.py", str(cli_cfg)])
    assert resolved == str(env_cfg)


def test_resolve_train_config_path_prefers_repo_default_over_fallback():
    resolved = resolve_train_config_path([])
    assert resolved.endswith("configs/snake_env_default.yaml")


def test_resolve_train_config_path_uses_fallback_when_default_missing(tmp_path, monkeypatch):
    project_root = tmp_path / "project"
    project_root.mkdir()
    fallback_cfg = project_root / "snake_env_config.yaml"
    fallback_cfg.write_text("seed: 3\n", encoding="utf-8")

    monkeypatch.delenv("SNAKE_CONFIG", raising=False)
    monkeypatch.setattr("mlsnake.utils.paths.get_project_root", lambda: project_root)

    resolved = resolve_train_config_path([])
    assert resolved == str(fallback_cfg)


def test_resolve_train_config_path_cli_overrides_project_default(tmp_path, monkeypatch):
    """argv[1] should override the project-root default config."""
    cli_cfg = tmp_path / "custom.yaml"
    cli_cfg.write_text("seed: 99\n", encoding="utf-8")

    # Ensure SNAKE_CONFIG is not set so argv[1] decides.
    monkeypatch.delenv("SNAKE_CONFIG", raising=False)
    resolved = resolve_train_config_path(["train_snake_dqn.py", str(cli_cfg)])
    assert resolved == str(cli_cfg)


def test_resolve_model_path_uses_project_root_for_relative_dir(tmp_path):
    """Relative model_dir is resolved against project root per plan."""
    from mlsnake.utils.paths import get_project_root

    script_file = tmp_path / "train_snake_dqn.py"
    script_file.write_text("# stub\n", encoding="utf-8")
    cfg = load_config(str(get_project_root() / "configs" / "snake_env_default.yaml"))

    path = resolve_model_path(cfg, script_file=str(script_file))
    root = get_project_root()
    expected = str(root / "models" / "snake_dqn" / "snake_dqn.pth")
    assert path == expected
