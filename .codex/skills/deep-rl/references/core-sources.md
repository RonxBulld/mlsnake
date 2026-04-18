# Deep RL Source Index

Use this file first. It is the routing layer for the rest of the reference set, not the place to answer every RL question directly.

## Source Priority

1. Repo facts if the task is about this repository.
2. Official algorithm docs for explanatory overviews and implementation notes.
3. Original papers for objectives, update rules, and exact algorithm claims.
4. Trusted implementation guides for defaults, pitfalls, and experiment practice.
5. Secondary summaries only for navigation.

## Which File To Read Next

| User intent | Read this file |
| --- | --- |
| Compare DQN, PPO, SAC, TD3, A3C, TRPO, DDPG, HER, IMPALA, Ape-X, or modern extensions | `algorithms-classic-and-modern.md` |
| Train from raw pixels, avoid manual features, use visual RL, world models, or end-to-end methods | `end-to-end-raw-observation.md` |
| Choose a backbone, recurrent memory, transformer, critic head, or latent model | `architectures.md` |
| Run environments on GPU, reduce CPU-GPU transfer, or vectorize environment execution | `environment-execution-and-vectorization.md` |
| Tune hyperparameters, design experiments, or evaluate results reliably | `tuning-and-evaluation.md` |
| Adapt the answer to this Snake repo | `repo-integration.md` |

## High-Value Official Docs

- RL intro: https://spinningup.openai.com/en/latest/spinningup/rl_intro.html
- DDPG: https://spinningup.openai.com/en/latest/algorithms/ddpg.html
- PPO: https://spinningup.openai.com/en/latest/algorithms/ppo.html
- SAC: https://spinningup.openai.com/en/latest/algorithms/sac.html
- TD3: https://spinningup.openai.com/en/latest/algorithms/td3.html
- TRPO: https://spinningup.openai.com/en/latest/algorithms/trpo.html
- SB3 RL tips: https://stable-baselines3.readthedocs.io/en/master/guide/rl_tips.html
- SB3 custom env guide: https://stable-baselines3.readthedocs.io/en/master/guide/custom_env.html

## High-Value Implementation Docs

- Stable-Baselines3 module docs:
  - DQN: https://stable-baselines3.readthedocs.io/en/master/modules/dqn.html
  - A2C: https://stable-baselines3.readthedocs.io/en/master/modules/a2c.html
  - PPO: https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html
  - SAC: https://stable-baselines3.readthedocs.io/en/master/modules/sac.html
  - TD3: https://stable-baselines3.readthedocs.io/en/master/modules/td3.html
  - HER: https://stable-baselines3.readthedocs.io/en/master/modules/her.html
- RL Baselines3 Zoo: https://rl-baselines3-zoo.readthedocs.io/en/master/
- CleanRL: https://docs.cleanrl.dev/
- Gymnasium vector environments: https://gymnasium.farama.org/main/api/vector/
- TorchRL `ParallelEnv`: https://docs.pytorch.org/rl/main/reference/generated/torchrl.envs.ParallelEnv.html
- TorchRL IsaacLab integration: https://docs.pytorch.org/rl/main/reference/isaaclab.html
- EnvPool: https://arxiv.org/abs/2206.10558
- Brax: https://arxiv.org/abs/2106.13281
- SEED RL: https://arxiv.org/abs/1910.06591
- Pgx: https://arxiv.org/abs/2303.17503
- WarpDrive: https://jmlr.org/papers/v23/22-0185.html
- CuLE: https://github.com/NVlabs/cule

## Grok Share Page

- Source: https://grok.com/share/bGVnYWN5_a4387e29-177f-48d5-9b9b-1a42fe031516
- Role: dense topic map for DRL areas worth covering.
- Limitation: treat it as a secondary summary. Re-check actionable claims against an official doc, paper, or repo evidence before acting on them.
