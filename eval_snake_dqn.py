"""Evaluation script for trained Snake DQN models (no training).

English: Run a fixed number of evaluation episodes using a saved Dueling DQN.
中文：仅使用已训练好的 DQN 模型做评估，不进行任何训练或经验回放。
"""
from __future__ import annotations

import os
import sys
import ast
import argparse
from types import SimpleNamespace
from typing import Dict, Any, List

import numpy as np
import torch

from xuancesnakeenv import XuanceSnakeEnv
from dqn_models import DuelingDQN, DuelingQRDQN


def _read_simple_yaml(path: str) -> Dict[str, Any]:
    """Minimal YAML reader for the flat config we use.

    支持：key: value（字符串/数字/布尔）、key: [list]。
    忽略：注释与空行。若存在复杂 YAML 结构请改用 PyYAML。
    """
    data: Dict[str, Any] = {}
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if ":" not in line:
                continue
            key, val = line.split(":", 1)
            key = key.strip()
            val = val.strip()
            if val.startswith("#") or val == "":
                # allow lines like: key: # comment
                continue
            # strip trailing comments
            if "#" in val:
                val = val.split("#", 1)[0].strip()
            # parse
            if val.startswith("[") and val.endswith("]"):
                try:
                    data[key] = ast.literal_eval(val)
                    continue
                except Exception:
                    pass
            if (val.startswith('"') and val.endswith('"')) or (
                val.startswith("'") and val.endswith("'")
            ):
                data[key] = val[1:-1]
                continue
            if val.lower() in ("true", "false"):
                data[key] = val.lower() == "true"
                continue
            try:
                if "." in val:
                    data[key] = float(val)
                else:
                    data[key] = int(val)
                continue
            except Exception:
                data[key] = val
    return data


def _set_global_seeds(seed: int) -> int:
    """Set Python/NumPy/Torch seeds for reproducible evaluation."""
    try:
        s = int(seed)
    except Exception:
        s = 1
    import random

    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    return s


def _build_model(config: Dict[str, Any], env: XuanceSnakeEnv, device: torch.device) -> DuelingDQN:
    """Construct Dueling DQN using the same hyperparams as training."""
    c, h, w = env.observation_space.shape
    n_actions = env.action_space.n
    model = DuelingDQN(
        in_shape=(c, h, w),
        n_actions=n_actions,
        kernels=config.get("kernels", (3, 3, 3)),
        strides=config.get("strides", (1, 1, 2)),
        filters=config.get("filters", (8, 16, 32)),
        fc_hidden=config.get("fc_hidden_sizes", (32, 16)),
        activation=config.get("activation", "relu"),
    ).to(device)
    return model


def _build_qrdqn_model(config: Dict[str, Any], env: XuanceSnakeEnv, device: torch.device) -> DuelingQRDQN:
    """Construct Dueling QR-DQN model (distributional)."""
    c, h, w = env.observation_space.shape
    n_actions = env.action_space.n
    num_quantiles = int(config.get("num_quantiles", 51))
    if num_quantiles <= 0:
        num_quantiles = 51
    model = DuelingQRDQN(
        in_shape=(c, h, w),
        n_actions=n_actions,
        num_quantiles=num_quantiles,
        kernels=config.get("kernels", (3, 3, 3)),
        strides=config.get("strides", (1, 1, 2)),
        filters=config.get("filters", (8, 16, 32)),
        fc_hidden=config.get("fc_hidden_sizes", (32, 16)),
        activation=config.get("activation", "relu"),
    ).to(device)
    return model


def _load_checkpoint(model: torch.nn.Module, path: str, device: torch.device) -> None:
    """Load weights saved by SnakePerDuelingDDQNAgent.save_model()."""
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict) and "online" in ckpt:
        state_dict = ckpt["online"]
    else:
        state_dict = ckpt
    model.load_state_dict(state_dict)
    model.eval()


def evaluate(
    cfg_path: str,
    model_path: str | None,
    episodes: int,
    device_str: str | None = None,
    epsilon: float = 0.0,
    render: bool = False,
    seed: int | None = None,
    algo: str | None = None,
    cvar_alpha: float | None = None,
) -> None:
    # 读取配置
    cfg_dict = _read_simple_yaml(cfg_path)

    # 可选：覆盖种子与渲染配置
    if seed is not None:
        cfg_dict["env_seed"] = int(seed)
        cfg_dict["seed"] = int(seed)
    if render:
        cfg_dict["render"] = True
        cfg_dict["render_mode"] = "human"
    else:
        cfg_dict["render"] = False

    cfg = SimpleNamespace(**cfg_dict)

    # 设备选择：若配置要求 CUDA 但不可用，则回退 CPU
    dev_str = device_str or str(getattr(cfg, "device", "cpu"))
    if dev_str.startswith("cuda") and not torch.cuda.is_available():
        print(f"WARNING: requested device '{dev_str}' unavailable, falling back to CPU.")
        dev_str = "cpu"
    device = torch.device(dev_str)

    # 全局随机种子（便于复现评估）
    eval_seed = int(seed if seed is not None else getattr(cfg, "seed", 1))
    _set_global_seeds(eval_seed)

    # 创建环境（单环境评估）
    env = XuanceSnakeEnv(cfg)
    print(
        f"Eval env created: {env.width}x{env.height}, "
        f"frame_stack={env.frame_stack}, device={device.type}"
    )

    # 模型路径（若未显式指定，则基于配置 model_dir 推断）
    if model_path is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        raw_model_dir = cfg_dict.get("model_dir", "./models/snake_dqn/")
        if os.path.isabs(raw_model_dir):
            model_dir = raw_model_dir
        else:
            model_dir = os.path.abspath(os.path.join(script_dir, raw_model_dir))
        model_path = os.path.join(model_dir, "snake_dqn.pth")

    if not os.path.isfile(model_path):
        print(f"ERROR: model checkpoint not found: {model_path}")
        sys.exit(1)

    # 算法 / 风险配置（优先使用显式参数，其次回退到配置文件）
    algo_name = str(algo or cfg_dict.get("algo", "dqn")).lower()
    cfg_cvar_alpha = float(cfg_dict.get("cvar_alpha", 1.0))
    eval_cvar_alpha = float(cvar_alpha if cvar_alpha is not None else cfg_cvar_alpha)
    eval_cvar_alpha = float(max(1e-3, min(1.0, eval_cvar_alpha)))

    # 构建并加载模型
    if algo_name == "qrdqn":
        model = _build_qrdqn_model(cfg_dict, env, device)
    else:
        model = _build_model(cfg_dict, env, device)
    _load_checkpoint(model, model_path, device)
    print(f"Loaded model from: {model_path}")

    # 评估循环
    returns: List[float] = []
    lengths: List[int] = []
    foods: List[int] = []
    reasons: List[str] = []

    greedy_eps = max(0.0, float(epsilon))
    print(
        f"Start evaluation: episodes={episodes}, epsilon={greedy_eps:.3f}, "
        f"render={'ON' if render else 'OFF'}"
    )

    for ep in range(1, episodes + 1):
        # 可选：为每个 episode 派生一个子种子
        env_seed = eval_seed + ep - 1
        try:
            env.seed(env_seed)
        except Exception:
            pass

        obs, info = env.reset()
        done = False
        terminated = False
        truncated = False
        ep_return = 0.0
        ep_len = 0

        while not (terminated or truncated):
            if greedy_eps > 0.0 and np.random.rand() < greedy_eps:
                act = int(env.action_space.sample())
            else:
                with torch.no_grad():
                    x = torch.as_tensor(obs, device=device).unsqueeze(0)
                    if algo_name == "qrdqn":
                        # Distributional: aggregate quantiles into scalar Q using CVaR or mean.
                        dist = model(x)  # (1, A, N)
                        num_quantiles = dist.shape[-1]
                        taus = torch.linspace(
                            0.0 + 0.5 / num_quantiles,
                            1.0 - 0.5 / num_quantiles,
                            num_quantiles,
                            device=dist.device,
                        )
                        if eval_cvar_alpha >= 1.0:
                            q = dist.mean(dim=-1)
                        else:
                            mask = (taus <= eval_cvar_alpha).float()
                            if mask.sum() <= 0:
                                q = dist.mean(dim=-1)
                            else:
                                mask = mask / mask.sum()
                                q = (dist * mask.view(1, 1, -1)).sum(dim=-1)
                    else:
                        q = model(x)
                    act = int(q.argmax(dim=1).item())

            obs, reward, terminated, truncated, info = env.step(act)
            ep_return += float(reward)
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

    # 汇总指标
    def _safe_stats(xs: List[float]) -> tuple[float, float, float, float]:
        arr = np.asarray(xs, dtype=np.float64)
        return float(arr.mean()), float(arr.min()), float(arr.max()), float(arr.std(ddof=0))

    avg_foods, min_foods, max_foods, std_foods = _safe_stats(foods)
    avg_len, min_len, max_len, std_len = _safe_stats(lengths)
    avg_ret, min_ret, max_ret, std_ret = _safe_stats(returns)

    # 终止原因统计
    reason_counts: Dict[str, int] = {}
    for r in reasons:
        reason_counts[r] = reason_counts.get(r, 0) + 1

    print("\n==== Evaluation Summary ====")
    print(f"Episodes            : {episodes}")
    print(
        f"Foods per episode   : avg={avg_foods:.2f}, min={min_foods}, "
        f"max={max_foods}, std={std_foods:.2f}"
    )
    print(
        f"Steps per episode   : avg={avg_len:.1f}, min={min_len}, "
        f"max={max_len}, std={std_len:.1f}"
    )
    print(
        f"Total return        : avg={avg_ret:.3f}, min={min_ret:.3f}, "
        f"max={max_ret:.3f}, std={std_ret:.3f}"
    )
    print("End reasons         :")
    for r, cnt in sorted(reason_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  - {r}: {cnt}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a trained Snake DQN policy without further training.\n"
            "评估已训练好的 DQN 模型性能（不进行训练）。"
        )
    )
    parser.add_argument(
        "--config",
        type=str,
        default=os.environ.get("SNAKE_CONFIG", "snake_env_config.yaml"),
        help="Path to YAML config (default: snake_env_config.yaml or $SNAKE_CONFIG).",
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

    args = parser.parse_args(argv)

    evaluate(
        cfg_path=args.config,
        model_path=args.model,
        episodes=args.episodes,
        device_str=args.device,
        epsilon=args.epsilon,
        render=args.render,
        seed=args.seed,
        algo=args.algo,
        cvar_alpha=args.cvar_alpha,
    )


if __name__ == "__main__":
    main()
