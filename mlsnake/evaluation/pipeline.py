"""Evaluation application entrypoints."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

import torch

from mlsnake.config.env_config import load_config
from mlsnake.config.train_config import resolve_model_path
from mlsnake.env import SnakeEnv, SnakeEnvSettings
from mlsnake.env.settings import RewardSettings
from mlsnake.env.tensor_snake_env import TensorSnakeEnv
from mlsnake.utils.runtime import select_device, set_global_seeds

from .policy import choose_action
from .stats import save_summary_json, summarize_and_print


def _resolve_eval_backend(
    *,
    config: Any,
    device: Any,
    render: bool,
    eval_backend: str,
) -> str:
    """Resolve whether evaluation should use the CPU or tensor-native env."""

    backend = str(eval_backend).lower()
    if backend not in {"auto", "gpu", "cpu"}:
        raise ValueError(f"unsupported eval backend: {eval_backend}")
    if backend == "cpu":
        return "cpu"
    if backend == "gpu":
        if render:
            raise ValueError("eval_backend='gpu' does not support render=True")
        return "gpu"
    if (
        device.type == "cuda"
        and str(config.vector.vector_backend).lower() == "gpu"
        and not render
    ):
        return "gpu"
    return "cpu"


def _build_eval_env(
    *,
    config: Any,
    device: Any,
    render: bool,
    eval_backend: str,
) -> tuple[Any, str]:
    """Construct the requested evaluation environment backend."""

    backend = _resolve_eval_backend(
        config=config,
        device=device,
        render=render,
        eval_backend=eval_backend,
    )
    if backend == "gpu":
        env = TensorSnakeEnv(
            num_envs=1,
            width=int(config.env.width),
            height=int(config.env.height),
            max_episode_steps=int(config.env.max_episode_steps),
            max_starvation_steps=int(config.env.max_starvation_steps),
            device=device,
            frame_stack=int(config.env.frame_stack),
            seed=int(config.env.env_seed),
            reward_settings=RewardSettings.from_source(config.reward, config.env),
            use_reachability_channel=bool(config.agent.use_reachability_channel),
        )
        return env, backend

    env = SnakeEnv(SnakeEnvSettings.from_sources(config.env, config.reward))
    return env, backend


def _single_env_info(raw_info: dict[str, Any], *, backend: str) -> dict[str, Any]:
    """Normalize backend-specific info payloads into one single-env mapping."""

    if backend == "cpu":
        return raw_info

    info: dict[str, Any] = {}
    for key, value in raw_info.items():
        if isinstance(value, torch.Tensor):
            info[key] = value[0] if value.ndim > 0 else value
        elif isinstance(value, list):
            info[key] = value[0] if value else None
        else:
            info[key] = value

    if "scores" in info and "score" not in info:
        try:
            info["score"] = int(info["scores"].item())
        except Exception:
            pass
    if "reason" in info and isinstance(info["reason"], list):
        info["reason"] = info["reason"][0] if info["reason"] else None
    return info


def _reset_eval_env(env: Any, *, backend: str) -> tuple[Any, dict[str, Any]]:
    """Reset a single evaluation environment across both backends."""

    obs, info = env.reset()
    if backend == "gpu":
        return obs[0], _single_env_info(info, backend=backend)
    return obs, info


def _step_eval_env(
    env: Any,
    action: int,
    *,
    backend: str,
) -> tuple[Any, float, bool, bool, dict[str, Any]]:
    """Step a single evaluation environment across both backends."""

    if backend == "cpu":
        obs, reward, terminated, truncated, info = env.step(action)
        return obs, float(reward), bool(terminated), bool(truncated), info

    action_t = torch.tensor([int(action)], dtype=torch.int64, device=env.device)
    obs, reward, terminated, truncated, info = env.step(action_t)
    return (
        obs[0],
        float(reward[0].item()),
        bool(terminated[0].item()),
        bool(truncated[0].item()),
        _single_env_info(info, backend=backend),
    )


def evaluate(
    *,
    cfg_path: str,
    model_path: str | None,
    episodes: int,
    script_file: str | None,
    device_str: str | None = None,
    epsilon: float = 0.0,
    render: bool = False,
    seed: int | None = None,
    algo: str | None = None,
    cvar_alpha: float | None = None,
    summary_json_path: str | None = None,
    safe_greedy: bool = False,
    eval_backend: str = "auto",
) -> dict[str, object]:
    """Run model evaluation loop and print summary metrics."""
    config = load_config(cfg_path)
    cfg_overrides: dict[str, Any] = {}
    if seed is not None:
        cfg_overrides["seed"] = int(seed)
        cfg_overrides["env_seed"] = int(seed)
    if render:
        cfg_overrides["render"] = True
        cfg_overrides["render_mode"] = "human"
    else:
        cfg_overrides["render"] = False
    config = config.with_overrides(**cfg_overrides)

    device = select_device(device_str or str(config.runtime.device))

    eval_seed = int(seed if seed is not None else config.runtime.seed)
    set_global_seeds(eval_seed)

    env, resolved_backend = _build_eval_env(
        config=config,
        device=device,
        render=render,
        eval_backend=eval_backend,
    )
    print(
        f"Eval env created: {env.width}x{env.height}, "
        f"frame_stack={env.frame_stack}, device={device.type}, backend={resolved_backend}"
    )

    if model_path is None:
        model_path = resolve_model_path(config, script_file=script_file)
    if not os.path.isfile(model_path):
        print(f"ERROR: model checkpoint not found: {model_path}")
        sys.exit(1)

    from mlsnake.agents.factory import build_eval_model, load_checkpoint

    algo_name = str(algo or config.agent.algo).lower()
    eval_config = config.with_overrides(algo=algo_name)
    eval_cvar_alpha = float(
        cvar_alpha if cvar_alpha is not None else config.agent.cvar_alpha
    )
    eval_cvar_alpha = float(max(1e-3, min(1.0, eval_cvar_alpha)))

    model = build_eval_model(
        eval_config,
        obs_shape=tuple(int(v) for v in env.observation_space.shape),
        n_actions=int(env.action_space.n),
        device=device,
    )
    load_checkpoint(model, model_path, device)
    print(f"Loaded model from: {model_path}")

    returns: list[float] = []
    lengths: list[int] = []
    foods: list[int] = []
    reasons: list[str] = []

    greedy_eps = max(0.0, float(epsilon))
    print(
        f"Start evaluation: episodes={episodes}, epsilon={greedy_eps:.3f}, "
        f"render={'ON' if render else 'OFF'}, safe_greedy={'ON' if safe_greedy else 'OFF'}"
    )

    for ep in range(1, episodes + 1):
        env_seed = eval_seed + ep - 1
        try:
            env.seed(env_seed)
        except Exception:
            pass

        obs, _info = _reset_eval_env(env, backend=resolved_backend)
        terminated = False
        truncated = False
        ep_return = 0.0
        ep_len = 0
        info: dict[str, Any] = {}

        while not (terminated or truncated):
            act = choose_action(
                model=model,
                obs=obs,
                algo=algo_name,
                cvar_alpha=eval_cvar_alpha,
                epsilon=greedy_eps,
                env=env,
                device=device,
                safe_greedy=safe_greedy,
                agent_cfg=config.agent,
            )
            obs, reward, terminated, truncated, info = _step_eval_env(
                env,
                act,
                backend=resolved_backend,
            )
            ep_return += reward
            ep_len += 1

        score = int(info.get("score", getattr(env, "score", 0)))
        reason = str(info.get("reason", "unknown"))
        returns.append(ep_return)
        lengths.append(ep_len)
        foods.append(score)
        reasons.append(reason)

        print(
            f"[Eval Episode {ep:03d}] "
            f"foods={score} | steps={ep_len} | return={ep_return:.3f} | reason={reason}"
        )

    summary = summarize_and_print(
        episodes=episodes,
        foods=foods,
        lengths=lengths,
        returns=returns,
        reasons=reasons,
    )
    if summary_json_path:
        save_summary_json(summary, summary_json_path)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    from mlsnake.config.env_config import DEFAULT_CONFIG_PATH

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a trained Snake DQN policy without further training.\n"
            "评估已训练好的 DQN 模型性能（不进行训练）。"
        )
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help=f"Path to YAML config (default: {DEFAULT_CONFIG_PATH} or $SNAKE_CONFIG).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to model checkpoint (.pth). Default: use model_dir/snake_dqn.pth from config.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=20,
        help="Number of evaluation episodes to run (default: 20).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override device string, e.g. 'cpu' or 'cuda:0'. Default: use config.device.",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.0,
        help="Evaluation epsilon for epsilon-greedy (0.0 = purely greedy).",
    )
    parser.add_argument(
        "--algo",
        type=str,
        default=None,
        help="RL algorithm for evaluation: 'dqn' or 'qrdqn'. Default: use config.algo or 'dqn'.",
    )
    parser.add_argument(
        "--cvar_alpha",
        type=float,
        default=None,
        help="CVaR risk level for QR-DQN evaluation (1.0 = risk-neutral mean).",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Enable human-mode rendering during evaluation (may be slow on servers).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Evaluation seed. Default: use 'seed' from config.",
    )
    parser.add_argument(
        "--summary-json",
        type=str,
        default=None,
        help="Optional path to save structured evaluation summary JSON.",
    )
    parser.add_argument(
        "--safe-greedy",
        action="store_true",
        help="Avoid one-step wall/self deaths during evaluation for diagnostics only.",
    )
    parser.add_argument(
        "--eval-backend",
        type=str,
        default="auto",
        choices=("auto", "gpu", "cpu"),
        help=(
            "Evaluation backend: auto selects TensorSnakeEnv when device is CUDA, "
            "vector_backend is gpu, and render is off."
        ),
    )
    return parser


def eval_main(argv: list[str] | None = None, *, script_file: str | None = None) -> None:
    """CLI wrapper for backward-compatible eval script arguments."""
    from mlsnake.config.train_config import resolve_train_config_path

    parser = _build_parser()
    args = parser.parse_args(argv)
    cfg_path = args.config
    if cfg_path is None:
        cfg_path = resolve_train_config_path([])
    evaluate(
        cfg_path=cfg_path,
        model_path=args.model,
        episodes=args.episodes,
        script_file=script_file,
        device_str=args.device,
        epsilon=args.epsilon,
        render=args.render,
        seed=args.seed,
        algo=args.algo,
        cvar_alpha=args.cvar_alpha,
        summary_json_path=args.summary_json,
        safe_greedy=args.safe_greedy,
        eval_backend=args.eval_backend,
    )
