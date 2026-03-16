import numpy as np
from argparse import Namespace

from mlsnake.env import SnakeEnvSettings, XuanceSnakeEnv


def test_reset_and_step_shapes():
    cfg = Namespace(width=10, height=10, frame_stack=4, max_episode_steps=50,
                    render=False, render_mode='rgb_array', env_seed=123)
    env = XuanceSnakeEnv(SnakeEnvSettings.from_sources(cfg))
    obs, info = env.reset()
    assert isinstance(info, dict)
    assert obs.dtype == np.uint8
    assert obs.shape[0] == 4 * cfg.frame_stack
    assert obs.shape[1] == cfg.height and obs.shape[2] == cfg.width

    o2, r, term, trunc, info = env.step(env.action_space.sample())
    assert o2.shape == obs.shape
    assert isinstance(r, (float, int))
    assert isinstance(term, (bool, np.bool_))
    assert isinstance(trunc, (bool, np.bool_))
