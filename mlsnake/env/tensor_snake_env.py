"""Tensor-native batched Snake environment.

This module keeps the game state in a compact integer grid so the full
step/reset path can run as batched torch tensor operations on either CPU or
CUDA devices. The CPU reference logic in ``mlsnake/core`` remains untouched.
"""

from __future__ import annotations

from typing import Any

import torch
from gymnasium.spaces import Box, Discrete

from mlsnake.env.settings import RewardSettings
from mlsnake.env.tensor_reward_support import build_factor_schedule, compute_batched_rewards


class TensorSnakeEnv:
    """Batched Snake environment backed by torch tensors.

    Notes
    -----
    - Grid encoding follows the plan contract:
      ``-2=wall, -1=food, 0=empty, 1..K=body/head`` with ``K`` as head value.
    - ``step()`` auto-resets finished environments and returns terminal stacked
      observations separately inside ``info``.
    - Observations keep the existing project contract:
      CHW ``uint8`` in ``[0, 255]`` with ``4 * frame_stack`` channels.
    """

    EMPTY = 0
    FOOD = -1
    WALL = -2

    REASON_NONE = 0
    REASON_HIT_WALL = 1
    REASON_HIT_SELF = 2
    REASON_STARVATION = 3
    REASON_TIME_LIMIT = 4

    _ACTION_OFFSETS = (-1, 0, 1)
    _DIR_DY = (-1, 0, 1, 0)
    _DIR_DX = (0, 1, 0, -1)
    _REASON_NAMES = {
        REASON_NONE: None,
        REASON_HIT_WALL: "hit_wall",
        REASON_HIT_SELF: "hit_self",
        REASON_STARVATION: "starvation",
        REASON_TIME_LIMIT: "time_limit",
    }

    def __init__(
        self,
        *,
        num_envs: int,
        width: int,
        height: int,
        max_episode_steps: int,
        max_starvation_steps: int,
        device: str | torch.device,
        frame_stack: int = 4,
        seed: int | None = None,
        reward_settings: RewardSettings | None = None,
        use_reachability_channel: bool = False,
    ) -> None:
        """Create a batched tensor environment.

        The class intentionally accepts a small explicit config surface for
        clarity and to match the Phase 1 plan contract.
        """

        if int(num_envs) <= 0:
            raise ValueError(f"num_envs must be positive, got {num_envs}")
        if int(width) <= 0 or int(height) <= 0:
            raise ValueError(f"invalid board size: width={width}, height={height}")
        if int(frame_stack) <= 0:
            raise ValueError(f"frame_stack must be positive, got {frame_stack}")
        if int(max_episode_steps) <= 0:
            raise ValueError(
                f"max_episode_steps must be positive, got {max_episode_steps}"
            )
        if int(max_starvation_steps) < 0:
            raise ValueError(
                "max_starvation_steps must be non-negative, "
                f"got {max_starvation_steps}"
            )

        self.num_envs = int(num_envs)
        self.width = int(width)
        self.height = int(height)
        self.frame_stack = int(frame_stack)
        self.max_episode_steps = int(max_episode_steps)
        self.max_starvation_steps = int(max_starvation_steps)
        self.device = torch.device(device)
        self.reward_settings = reward_settings or RewardSettings()
        self.global_steps = 0

        # Track 2 Phase 2.1: optional 5th observation channel carrying a
        # boolean flood-fill reachability mask from the snake head. Kept
        # opt-in so the 4-channel mainline behaviour is byte-for-byte
        # unchanged until an experiment explicitly enables it.
        self.use_reachability_channel = bool(use_reachability_channel)
        self._channels_per_frame = 5 if self.use_reachability_channel else 4

        # The tensor env still exposes Gym-like spaces for downstream reuse.
        self.action_space = Discrete(3)
        self.observation_space = Box(
            low=0,
            high=255,
            shape=(self._channels_per_frame * self.frame_stack, self.height, self.width),
            dtype="uint8",
        )

        # Small constant tensors live on the target device to avoid transfers.
        self._batch_indices = torch.arange(self.num_envs, device=self.device)
        self._action_offsets = torch.tensor(self._ACTION_OFFSETS, dtype=torch.int64, device=self.device)
        self._dir_dy = torch.tensor(self._DIR_DY, dtype=torch.int64, device=self.device)
        self._dir_dx = torch.tensor(self._DIR_DX, dtype=torch.int64, device=self.device)
        self._center_y = self.height // 2
        self._center_x = self.width // 2

        # Reuse a wall template when resetting subsets of environments.
        self._wall_grid = torch.zeros((self.height, self.width), dtype=torch.int32, device=self.device)
        self._wall_grid[0, :] = self.WALL
        self._wall_grid[-1, :] = self.WALL
        self._wall_grid[:, 0] = self.WALL
        self._wall_grid[:, -1] = self.WALL

        # Core environment state. Every tensor stays on ``self.device``.
        self.grid = self._wall_grid.unsqueeze(0).repeat(self.num_envs, 1, 1).clone()
        self.directions = torch.full((self.num_envs,), 1, dtype=torch.int64, device=self.device)
        self.scores = torch.zeros((self.num_envs,), dtype=torch.int32, device=self.device)
        self.steps = torch.zeros((self.num_envs,), dtype=torch.int32, device=self.device)
        self.last_food_steps = torch.zeros((self.num_envs,), dtype=torch.int32, device=self.device)
        self.snake_lengths = torch.ones((self.num_envs,), dtype=torch.int32, device=self.device)
        self.alive = torch.ones((self.num_envs,), dtype=torch.bool, device=self.device)
        self.frame_buffer = torch.zeros(
            (self.num_envs, self._channels_per_frame * self.frame_stack, self.height, self.width),
            dtype=torch.uint8,
            device=self.device,
        )

        # A torch Generator keeps sampling reproducible on the chosen device.
        self.generator = torch.Generator(device=self.device)
        self._forced_food_flat_positions: torch.Tensor | None = None
        if seed is not None:
            self.seed(int(seed))

        self._shape_factor_schedule = self._build_factor_schedule(start=int(self.reward_settings.shape_anneal_from_steps), duration=int(self.reward_settings.shape_anneal_duration_steps))
        self._speed_factor_schedule = self._build_factor_schedule(start=int(self.reward_settings.speed_anneal_from_steps), duration=int(self.reward_settings.speed_anneal_duration_steps))

        # Start in a valid state so callers may inspect tensors immediately.
        self.reset()

    def seed(self, seed: int) -> int:
        """Set the environment sampling seed."""

        self.generator.manual_seed(int(seed))
        return int(seed)

    def set_forced_food_positions(self, food_positions: Any | None) -> None:
        """Optionally override the next food spawn positions.

        This hook exists to support deterministic parity tests when another
        implementation has already chosen the next food cell. Each position is a
        flattened ``y * width + x`` index, or ``-1`` to keep random sampling.
        The override is consumed by the next ``_spawn_food()`` call.
        """

        if food_positions is None:
            self._forced_food_flat_positions = None
            return

        positions = torch.as_tensor(food_positions, dtype=torch.int64, device=self.device).reshape(-1)
        if positions.numel() != self.num_envs:
            raise ValueError(
                "food position shape mismatch: "
                f"expected {self.num_envs} elements, got {positions.numel()}"
            )
        self._forced_food_flat_positions = positions

    @staticmethod
    def _build_factor_schedule(*, start: int, duration: int):
        """Build a tensor-compatible linear ``[1 -> 0]`` annealing schedule."""

        return build_factor_schedule(start=start, duration=duration)

    def _normalize_mask(self, mask: Any | None) -> torch.Tensor:
        """Convert optional reset masks into a device-local boolean tensor."""

        if mask is None:
            return torch.ones((self.num_envs,), dtype=torch.bool, device=self.device)
        mask_tensor = torch.as_tensor(mask, dtype=torch.bool, device=self.device).reshape(-1)
        if mask_tensor.numel() != self.num_envs:
            raise ValueError(
                "mask shape mismatch: "
                f"expected {self.num_envs} elements, got {mask_tensor.numel()}"
            )
        return mask_tensor

    @torch.no_grad()
    def _spawn_food(self, mask: torch.Tensor) -> None:
        """Spawn one food item per selected environment, uniformly over empties."""

        if not bool(mask.any()):
            return

        env_ids = self._batch_indices[mask]
        empty_mask = (self.grid[env_ids] == self.EMPTY).flatten(start_dim=1)
        has_empty = empty_mask.any(dim=1)
        if not bool(has_empty.any()):
            return

        valid_envs = env_ids[has_empty]
        weights = empty_mask[has_empty].to(dtype=torch.float32)
        sampled = torch.multinomial(weights, 1, generator=self.generator).squeeze(1)

        # Tests may request exact spawn cells so parity can be checked end-to-end.
        if self._forced_food_flat_positions is not None:
            forced = self._forced_food_flat_positions[valid_envs]
            use_forced = forced >= 0
            if bool(use_forced.any()):
                if not bool(torch.all(weights[use_forced, forced[use_forced]] > 0)):
                    raise ValueError("forced food position must point to an empty cell")
                sampled[use_forced] = forced[use_forced]
            self._forced_food_flat_positions = None

        food_y = torch.div(sampled, self.width, rounding_mode="floor")
        food_x = torch.remainder(sampled, self.width)
        self.grid[valid_envs, food_y, food_x] = self.FOOD

    @torch.no_grad()
    def _reset_mask(self, mask: torch.Tensor) -> None:
        """Reset a subset of environments in-place."""

        if not bool(mask.any()):
            return

        env_ids = self._batch_indices[mask]

        # Restore static walls, then drop a length-1 snake in the board center.
        self.grid[mask] = self._wall_grid
        self.grid[env_ids, self._center_y, self._center_x] = 1

        # Episode-local counters reset together to keep the state self-consistent.
        self.directions[mask] = 1
        self.scores[mask] = 0
        self.steps[mask] = 0
        self.last_food_steps[mask] = 0
        self.snake_lengths[mask] = 1
        self.alive[mask] = True

        self._spawn_food(mask)

        # Fresh episodes start with repeated identical frames in the stack.
        frames = self._get_observations(mask)
        self.frame_buffer[mask] = frames.repeat(1, self.frame_stack, 1, 1)

    @torch.no_grad()
    def reset(self, mask: Any | None = None) -> tuple[torch.Tensor, dict[str, Any]]:
        """Reset all environments or a masked subset."""

        reset_mask = self._normalize_mask(mask)
        self._reset_mask(reset_mask)
        info = {"reset_mask": reset_mask.clone(), "terminal_observation": None, "final_observation": None, "reason_codes": torch.zeros((self.num_envs,), dtype=torch.int64, device=self.device)}
        return self.frame_buffer.clone(), info

    @torch.no_grad()
    def _find_heads(self, grid: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return head coordinates for each environment in ``grid``."""

        source = self.grid if grid is None else grid
        flat = source.flatten(start_dim=1)
        head_flat = flat.argmax(dim=1)
        head_y = torch.div(head_flat, self.width, rounding_mode="floor")
        head_x = torch.remainder(head_flat, self.width)
        return head_y.to(torch.int64), head_x.to(torch.int64)

    @torch.no_grad()
    def _find_foods(self, grid: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(has_food, food_y, food_x)`` for each environment."""

        source = self.grid if grid is None else grid
        flat_food = (source == self.FOOD).flatten(start_dim=1)
        has_food = flat_food.any(dim=1)
        food_flat = flat_food.to(torch.int64).argmax(dim=1)
        food_y = torch.div(food_flat, self.width, rounding_mode="floor")
        food_x = torch.remainder(food_flat, self.width)
        return has_food, food_y.to(torch.int64), food_x.to(torch.int64)

    @torch.no_grad()
    def action_safety_info(self) -> dict[str, torch.Tensor]:
        """Return one-step safety and food-distance deltas for all actions."""

        head_y, head_x = self._find_heads()
        has_food, food_y, food_x = self._find_foods()
        candidate_dirs = (self.directions.view(-1, 1) + self._action_offsets.view(1, -1)) % 4
        new_y = head_y.view(-1, 1) + self._dir_dy[candidate_dirs]
        new_x = head_x.view(-1, 1) + self._dir_dx[candidate_dirs]

        in_bounds = (
            (new_y >= 0)
            & (new_y < self.height)
            & (new_x >= 0)
            & (new_x < self.width)
        )
        target_values = torch.full(
            (self.num_envs, 3),
            self.WALL,
            dtype=torch.int32,
            device=self.device,
        )
        if bool(in_bounds.any()):
            batch_idx = self._batch_indices.view(-1, 1).expand(-1, 3)
            target_values[in_bounds] = self.grid[
                batch_idx[in_bounds],
                new_y[in_bounds],
                new_x[in_bounds],
            ]

        ate_food = target_values == self.FOOD
        hit_wall = (~in_bounds) | (target_values == self.WALL)
        hit_self = (target_values > 0) & (target_values != 1)
        safe_mask = ~(hit_wall | hit_self)

        distance_delta = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        if bool(has_food.any()):
            curr_distance = (
                (head_y - food_y).abs() + (head_x - food_x).abs()
            ).to(torch.float32)
            next_distance = (
                (new_y - food_y.view(-1, 1)).abs()
                + (new_x - food_x.view(-1, 1)).abs()
            ).to(torch.float32)
            next_distance = torch.where(
                ate_food,
                torch.zeros_like(next_distance),
                next_distance,
            )
            valid_delta = has_food.view(-1, 1) & safe_mask
            distance_delta = torch.where(
                valid_delta,
                curr_distance.view(-1, 1) - next_distance,
                distance_delta,
            )

        if self.max_starvation_steps > 0:
            hunger_ratio = torch.clamp(
                self.last_food_steps.to(torch.float32) / float(self.max_starvation_steps),
                min=0.0,
                max=1.0,
            )
        else:
            hunger_ratio = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)

        return {
            "safe_mask": safe_mask,
            "distance_delta": distance_delta,
            "hunger_ratio": hunger_ratio,
        }

    @torch.no_grad()
    def _compute_rewards(
        self,
        *,
        ate_food: torch.Tensor,
        terminated: torch.Tensor,
        hit_wall: torch.Tensor,
        hit_self: torch.Tensor,
        starvation: torch.Tensor,
        score: torch.Tensor,
        prev_last_food_steps: torch.Tensor,
        curr_distance: torch.Tensor,
        next_distance: torch.Tensor,
        has_curr_food: torch.Tensor,
        has_next_food: torch.Tensor,
        shape_factor: torch.Tensor,
        speed_factor: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute batched reward components to match ``RewardShaper``."""

        return compute_batched_rewards(
            reward_settings=self.reward_settings,
            ate_food=ate_food,
            terminated=terminated,
            hit_wall=hit_wall,
            hit_self=hit_self,
            starvation=starvation,
            score=score,
            prev_last_food_steps=prev_last_food_steps,
            curr_distance=curr_distance,
            next_distance=next_distance,
            has_curr_food=has_curr_food,
            has_next_food=has_next_food,
            shape_factor=shape_factor,
            speed_factor=speed_factor,
        )

    @torch.no_grad()
    def _finalize_episode_rewards(
        self,
        *,
        base_rewards: torch.Tensor,
        episode_ends: torch.Tensor,
        starvation: torch.Tensor,
        ep_lengths: torch.Tensor,
        ep_foods: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Apply episode-end reward adjustments with the shared reward contract."""

        from mlsnake.env.tensor_reward_support import finalize_batched_rewards

        return finalize_batched_rewards(
            reward_settings=self.reward_settings,
            rewards=base_rewards,
            episode_ends=episode_ends,
            starvation=starvation,
            ep_lengths=ep_lengths,
            ep_foods=ep_foods,
            global_step=int(self.global_steps),
        )

    @torch.no_grad()
    def _get_observations(self, mask: Any | None = None) -> torch.Tensor:
        """Encode current boards into CHW ``uint8`` frames.

        The body gradient follows the CPU reference ``state_to_grid`` encoder.
        The head itself is excluded from the body channel and represented only
        in channel 2. When ``use_reachability_channel`` is enabled a 5th
        channel carries the flood-fill reachability mask from the head
        (computed by ``mlsnake.env.reachability.batched_reachability``).
        """

        obs_mask = self._normalize_mask(mask)
        grid = self.grid[obs_mask]
        lengths = self.snake_lengths[obs_mask]
        n = int(grid.shape[0])
        if n == 0:
            return torch.empty(
                (0, self._channels_per_frame, self.height, self.width),
                dtype=torch.uint8,
                device=self.device,
            )

        # Channel layout matches the existing CPU environment:
        # empty, body-gradient, head, food.
        empty = (grid == self.EMPTY).to(torch.float32)
        lengths_i32 = lengths.view(-1, 1, 1)
        head_mask = grid == lengths_i32
        body_mask = (grid > 0) & ~head_mask

        lengths_f = lengths.to(torch.float32).view(-1, 1, 1).clamp_min(1.0)
        grid_f = grid.to(torch.float32)

        # Reference formula from ``mlsnake/core/grid_codec.py``:
        # body_value = 1 - (distance_from_head / (length + 1))
        #            = (cell_value + 1) / (length + 1)
        body_values = (grid_f + 1.0) / (lengths_f + 1.0)
        body = torch.where(body_mask, body_values, torch.zeros_like(body_values))
        head = head_mask.to(torch.float32)
        food = (grid == self.FOOD).to(torch.float32)

        channels = [empty, body, head, food]

        if self.use_reachability_channel:
            # Track 2: flood-fill reachability from head, treating walls and
            # body-except-head as obstacles. Imported lazily so envs that
            # never enable the flag do not pay for the module load.
            from mlsnake.env.reachability import batched_reachability

            head_yx = head_mask.view(n, -1).to(torch.int32).argmax(dim=1)
            head_y_local = torch.div(head_yx, self.width, rounding_mode="floor")
            head_x_local = torch.remainder(head_yx, self.width)
            reach = batched_reachability(
                grid, head_y_local.to(torch.int64), head_x_local.to(torch.int64),
                lengths.to(torch.int64),
            )
            channels.append(reach.to(torch.float32))

        frame = torch.stack(channels, dim=1)
        return (frame * 255.0).round().to(torch.uint8)

    @torch.no_grad()
    def _append_frames(self, frames: torch.Tensor) -> None:
        """Push one freshly rendered multi-channel frame into the stack.

        The slice width is ``self._channels_per_frame`` (4 in the mainline
        path, 5 when ``use_reachability_channel`` is enabled).
        """

        if self.frame_stack == 1:
            self.frame_buffer.copy_(frames)
            return
        cpf = self._channels_per_frame
        self.frame_buffer[:, :-cpf] = self.frame_buffer[:, cpf:].clone()
        self.frame_buffer[:, -cpf:] = frames

    @classmethod
    def reason_names(cls, reason_codes: torch.Tensor) -> list[str | None]:
        """Decode integer reason codes into human-readable names."""

        return [cls._REASON_NAMES[int(code)] for code in reason_codes.detach().cpu().tolist()]

    @torch.no_grad()
    def step(
        self,
        actions: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Advance every environment by one step.

        Step order mirrors the plan contract:
        direction update -> head lookup -> proposed move -> collision/food ->
        body aging -> head placement -> food spawn -> auto-reset.
        """

        action_tensor = torch.as_tensor(actions, dtype=torch.int64, device=self.device).reshape(-1)
        if action_tensor.numel() != self.num_envs:
            raise ValueError(
                "actions shape mismatch: "
                f"expected {self.num_envs} elements, got {action_tensor.numel()}"
            )
        if bool(((action_tensor < 0) | (action_tensor > 2)).any()):
            raise ValueError("actions must stay in {0, 1, 2}")

        # Directions always update first, even when the move later terminates.
        self.directions = (self.directions + self._action_offsets[action_tensor]) % 4
        self.steps += 1

        head_y, head_x = self._find_heads()
        has_curr_food, curr_food_y, curr_food_x = self._find_foods()
        curr_distance = (
            (head_y - curr_food_y).abs() + (head_x - curr_food_x).abs()
        ).to(torch.float32)
        new_y = head_y + self._dir_dy[self.directions]
        new_x = head_x + self._dir_dx[self.directions]

        in_bounds = (
            (new_y >= 0)
            & (new_y < self.height)
            & (new_x >= 0)
            & (new_x < self.width)
        )
        target_values = torch.full((self.num_envs,), self.WALL, dtype=torch.int32, device=self.device)
        if bool(in_bounds.any()):
            target_values[in_bounds] = self.grid[
                self._batch_indices[in_bounds],
                new_y[in_bounds],
                new_x[in_bounds],
            ]

        # The CPU reference allows moving into the current tail when not eating.
        ate_food = target_values == self.FOOD
        hit_wall = (~in_bounds) | (target_values == self.WALL)
        hit_self = (target_values > 0) & (target_values != 1)
        collision = hit_wall | hit_self

        prev_last_food_steps = self.last_food_steps.clone()
        next_last_food_steps = torch.where(
            ate_food,
            torch.zeros_like(self.last_food_steps),
            self.last_food_steps + 1,
        )
        starvation = (
            (~collision)
            & (~ate_food)
            & (self.max_starvation_steps > 0)
            & (next_last_food_steps >= self.max_starvation_steps)
        )
        terminated = collision | starvation
        truncated = (~terminated) & (self.steps >= self.max_episode_steps)
        done = terminated | truncated

        movers = ~collision
        decay_mask = movers & (~ate_food)
        if bool(decay_mask.any()):
            decrement_cells = (self.grid > 0) & decay_mask.view(-1, 1, 1)
            self.grid[decrement_cells] = self.grid[decrement_cells] - 1

        if bool(movers.any()):
            mover_ids = self._batch_indices[movers]
            head_values = self.snake_lengths[movers] + ate_food[movers].to(torch.int32)
            self.grid[mover_ids, new_y[movers], new_x[movers]] = head_values

        new_scores = self.scores + ate_food.to(torch.int32)
        new_lengths = self.snake_lengths + ate_food.to(torch.int32)

        if bool(ate_food.any()):
            self._spawn_food(ate_food)

        has_next_food, next_food_y, next_food_x = self._find_foods()
        next_head_y, next_head_x = self._find_heads()
        next_distance = (
            (next_head_y - next_food_y).abs() + (next_head_x - next_food_x).abs()
        ).to(torch.float32)

        shape_factor = self._shape_factor_schedule(self.global_steps, batch_size=self.num_envs, device=self.device)
        speed_factor = self._speed_factor_schedule(self.global_steps, batch_size=self.num_envs, device=self.device)
        reward_parts = self._compute_rewards(
            ate_food=ate_food,
            terminated=terminated,
            hit_wall=hit_wall,
            hit_self=hit_self,
            starvation=starvation,
            score=new_scores,
            prev_last_food_steps=prev_last_food_steps,
            curr_distance=curr_distance,
            next_distance=next_distance,
            has_curr_food=has_curr_food,
            has_next_food=has_next_food,
            shape_factor=shape_factor,
            speed_factor=speed_factor,
        )
        reward = reward_parts["total"]
        finalized = self._finalize_episode_rewards(
            base_rewards=reward,
            episode_ends=done,
            starvation=starvation,
            ep_lengths=self.steps,
            ep_foods=self.scores,
        )
        reward = finalized["final_total"]

        # Episode counters update even for terminal steps, mirroring SnakeEnv.
        self.last_food_steps = next_last_food_steps
        self.scores = new_scores
        self.snake_lengths = new_lengths
        self.alive = ~done

        frames = self._get_observations()
        self._append_frames(frames)
        next_safety_info = self.action_safety_info()

        # Keep terminal stacked observations before auto-reset overwrites them.
        terminal_observation = torch.zeros_like(self.frame_buffer)
        if bool(done.any()):
            terminal_observation[done] = self.frame_buffer[done]

        reason_codes = torch.zeros((self.num_envs,), dtype=torch.int64, device=self.device)
        reason_codes[hit_wall] = self.REASON_HIT_WALL
        reason_codes[hit_self] = self.REASON_HIT_SELF
        reason_codes[starvation] = self.REASON_STARVATION
        reason_codes[truncated] = self.REASON_TIME_LIMIT

        info = {
            "ate_food": ate_food.clone(),
            "collision": collision.clone(),
            "hit_wall": hit_wall.clone(),
            "hit_self": hit_self.clone(),
            "starvation": starvation.clone(),
            "reason_codes": reason_codes,
            "reason": self.reason_names(reason_codes),
            "prev_last_food_steps": prev_last_food_steps,
            "hunger_ratio": (
                torch.clamp(
                    prev_last_food_steps.to(torch.float32) / float(self.max_starvation_steps),
                    min=0.0,
                    max=1.0,
                )
                if self.max_starvation_steps > 0
                else torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
            ),
            "next_safe_mask": next_safety_info["safe_mask"].clone(),
            "next_hunger_ratio": next_safety_info["hunger_ratio"].clone(),
            "next_state_meta_valid": torch.ones(
                (self.num_envs,),
                dtype=torch.bool,
                device=self.device,
            ),
            "scores": self.scores.clone(),
            "steps": self.steps.clone(),
            "r_total": reward.clone(),
            "r_food": reward_parts["food"].clone(),
            "r_speed": reward_parts["speed"].clone(),
            "r_shape": reward_parts["shape"].clone(),
            "r_step": reward_parts["step"].clone(),
            "r_death": reward_parts["death"].clone(),
            "r_short": finalized["episode_short_penalty"].clone(),
            "r_starvation_extra": finalized["episode_starvation_penalty"].clone(),
            "shape_factor": shape_factor.clone(),
            "speed_factor": speed_factor.clone(),
            "terminal_observation": terminal_observation,
            "final_observation": terminal_observation,
        }

        if bool(done.any()):
            self._reset_mask(done)

        self.global_steps += self.num_envs

        return self.frame_buffer.clone(), reward, terminated.clone(), truncated.clone(), info

    def close(self) -> None:
        """Close the environment.

        The tensor environment has no external resources to release, but the
        method keeps the interface aligned with other env-like classes.
        """

        return None


__all__ = ["TensorSnakeEnv"]
