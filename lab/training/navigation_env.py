"""AMR Navigation Environment for Isaac Lab.

Defines a Gym-style RL environment for warehouse navigation with
obstacle avoidance using a Nova Carter robot.

Observation: LiDAR scan (256 rays) + goal relative position (dx, dy) + velocity (v, omega)
Action: linear velocity [-1, 1] m/s, angular velocity [-1, 1] rad/s
Reward: goal approach +1.0*(prev-curr dist), collision -10.0, time -0.01/step, goal reached +50.0
Termination: collision, goal reached, max steps (1000)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Try to import Isaac Lab / Isaac Sim dependencies. If unavailable, provide
# lightweight stubs so the module can still be parsed and tested outside of
# the Omniverse runtime.
# ---------------------------------------------------------------------------
try:
    import torch
    from omni.isaac.lab.envs import DirectRLEnv, DirectRLEnvCfg  # type: ignore[import]
    from omni.isaac.lab.scene import InteractiveSceneCfg  # type: ignore[import]
    from omni.isaac.lab.sim import SimulationCfg  # type: ignore[import]
    from omni.isaac.lab.utils import configclass  # type: ignore[import]

    ISAAC_LAB_AVAILABLE = True
except ImportError:
    # Lightweight stubs for linting / unit-testing outside Omniverse
    ISAAC_LAB_AVAILABLE = False

    import torch  # type: ignore[no-redef]

    class DirectRLEnv:  # type: ignore[no-redef]
        """Stub base class."""

        def __init__(self, cfg: Any, **kwargs: Any) -> None:
            self.cfg = cfg
            self.num_envs: int = getattr(cfg, "num_envs", 1)
            self.device: str = "cpu"

        def reset(self):  # noqa: ANN201
            ...

    @dataclass
    class DirectRLEnvCfg:  # type: ignore[no-redef]
        num_envs: int = 1

    @dataclass
    class InteractiveSceneCfg:  # type: ignore[no-redef]
        pass

    @dataclass
    class SimulationCfg:  # type: ignore[no-redef]
        dt: float = 1.0 / 60.0
        render_interval: int = 1

    def configclass(cls):  # type: ignore[no-redef]
        return dataclass(cls)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
LIDAR_NUM_RAYS: int = 256
LIDAR_MAX_RANGE: float = 20.0  # metres
MAX_EPISODE_STEPS: int = 1000
COLLISION_DISTANCE: float = 0.35  # metres — robot radius
GOAL_REACHED_DISTANCE: float = 0.5  # metres

# Reward coefficients
REWARD_GOAL_APPROACH: float = 1.0
REWARD_COLLISION: float = -10.0
REWARD_TIME_PENALTY: float = -0.01
REWARD_GOAL_REACHED: float = 50.0

# Arena bounds (metres)
ARENA_X_RANGE: tuple[float, float] = (-10.0, 10.0)
ARENA_Y_RANGE: tuple[float, float] = (-10.0, 10.0)

# Curriculum — goal distance brackets
CURRICULUM_BRACKETS: list[tuple[float, float]] = [
    (1.0, 3.0),   # easy
    (3.0, 6.0),   # medium
    (6.0, 10.0),  # hard
    (10.0, 14.0), # expert
]
CURRICULUM_SUCCESS_THRESHOLD: float = 0.7  # success rate to advance


# ---------------------------------------------------------------------------
# Scene & Environment configuration
# ---------------------------------------------------------------------------

@dataclass
class WarehouseSceneCfg:
    """Scene configuration for the warehouse navigation task."""

    warehouse_usd_path: str = "/Isaac/Environments/Warehouse/warehouse.usd"
    nova_carter_usd_path: str = "/Isaac/Robots/NovaCarter/nova_carter.usd"
    num_obstacles: int = 15
    ground_plane: bool = True


@dataclass
class WarehouseNavEnvCfg(DirectRLEnvCfg):
    """Full environment configuration."""

    # Simulation
    sim: SimulationCfg = field(default_factory=lambda: SimulationCfg(
        dt=1.0 / 60.0,
        render_interval=2,
    ))
    scene: WarehouseSceneCfg = field(default_factory=WarehouseSceneCfg)

    # Environment
    num_envs: int = 512
    max_episode_steps: int = MAX_EPISODE_STEPS
    decimation: int = 4  # apply action every 4 sim steps

    # Observation / action dimensions
    obs_dim: int = LIDAR_NUM_RAYS + 2 + 2  # 260
    act_dim: int = 2

    # Curriculum
    enable_curriculum: bool = True
    curriculum_success_threshold: float = CURRICULUM_SUCCESS_THRESHOLD


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class WarehouseNavEnv(DirectRLEnv):
    """Warehouse navigation environment for training an AMR policy.

    The agent (Nova Carter) must navigate to a goal position while avoiding
    obstacles detected via a 256-ray LiDAR scanner.

    Observation space:
        ``Box(260,)`` — 256 LiDAR range readings (normalised to [0, 1]),
        2 goal-relative position values (dx, dy), and 2 velocity values
        (linear v, angular omega).

    Action space:
        ``Box(2,)`` — target linear velocity [-1, 1] m/s and target angular
        velocity [-1, 1] rad/s.
    """

    cfg: WarehouseNavEnvCfg

    def __init__(self, cfg: WarehouseNavEnvCfg, **kwargs: Any) -> None:
        super().__init__(cfg, **kwargs)

        self.max_episode_steps = cfg.max_episode_steps

        # Per-environment state tensors
        self.robot_pos = torch.zeros((self.num_envs, 2), device=self.device)
        self.robot_yaw = torch.zeros(self.num_envs, device=self.device)
        self.robot_vel = torch.zeros((self.num_envs, 2), device=self.device)  # (v, omega)
        self.goal_pos = torch.zeros((self.num_envs, 2), device=self.device)
        self.prev_goal_dist = torch.zeros(self.num_envs, device=self.device)
        self.lidar_scans = torch.zeros(
            (self.num_envs, LIDAR_NUM_RAYS), device=self.device,
        )

        # Episode bookkeeping
        self.step_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.episode_return = torch.zeros(self.num_envs, device=self.device)

        # Curriculum state
        self._curriculum_level: int = 0
        self._success_buffer: list[float] = []
        self._success_window: int = 100

        # Obstacle positions (static per reset)
        self.obstacle_positions = torch.zeros(
            (self.num_envs, cfg.scene.num_obstacles, 2), device=self.device,
        )

        logger.info(
            "WarehouseNavEnv initialised — %d envs, obs=%d, act=%d, curriculum=%s",
            self.num_envs,
            cfg.obs_dim,
            cfg.act_dim,
            cfg.enable_curriculum,
        )

    # ------------------------------------------------------------------
    # Scene setup
    # ------------------------------------------------------------------

    def _setup_scene(self) -> None:
        """Load warehouse USD, spawn Nova Carter, and create LiDAR sensor.

        In a full Isaac Lab setup this would use the ``InteractiveScene`` API
        to load assets, attach sensors, and configure rigid-body properties.
        The implementation below is a representative scaffold.
        """
        logger.info("Setting up warehouse scene …")
        logger.info("  Warehouse USD : %s", self.cfg.scene.warehouse_usd_path)
        logger.info("  Robot USD     : %s", self.cfg.scene.nova_carter_usd_path)

        # In Isaac Lab the following calls would be made:
        # 1. Add warehouse USD as a static environment
        # 2. Spawn Nova Carter as an articulated robot
        # 3. Attach a 256-ray LiDAR sensor to the robot base_link
        # 4. Spawn dynamic obstacle prims (boxes, pallets)
        # These are omitted here for portability; they are performed by the
        # Isaac Lab InteractiveScene when running inside Omniverse.

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def _get_observations(self) -> torch.Tensor:
        """Compute the observation tensor for all environments.

        Returns:
            Tensor of shape ``(num_envs, 260)``
        """
        # Relative goal position in robot frame
        dx = self.goal_pos[:, 0] - self.robot_pos[:, 0]
        dy = self.goal_pos[:, 1] - self.robot_pos[:, 1]

        cos_yaw = torch.cos(self.robot_yaw)
        sin_yaw = torch.sin(self.robot_yaw)
        goal_rel_x = dx * cos_yaw + dy * sin_yaw
        goal_rel_y = -dx * sin_yaw + dy * cos_yaw

        goal_rel = torch.stack([goal_rel_x, goal_rel_y], dim=-1)  # (N, 2)
        lidar_norm = self.lidar_scans / LIDAR_MAX_RANGE  # (N, 256)

        obs = torch.cat([lidar_norm, goal_rel, self.robot_vel], dim=-1)  # (N, 260)
        return obs

    # ------------------------------------------------------------------
    # Action application
    # ------------------------------------------------------------------

    def _apply_actions(self, actions: torch.Tensor) -> None:
        """Apply velocity commands to the robot.

        Args:
            actions: Tensor of shape ``(num_envs, 2)`` with
                     [linear_vel, angular_vel] clipped to [-1, 1].
        """
        actions = torch.clamp(actions, -1.0, 1.0)

        linear_vel = actions[:, 0]   # m/s
        angular_vel = actions[:, 1]  # rad/s

        dt = self.cfg.sim.dt * self.cfg.decimation

        # Integrate kinematics (differential-drive approximation)
        self.robot_yaw += angular_vel * dt
        self.robot_pos[:, 0] += linear_vel * torch.cos(self.robot_yaw) * dt
        self.robot_pos[:, 1] += linear_vel * torch.sin(self.robot_yaw) * dt

        self.robot_vel[:, 0] = linear_vel
        self.robot_vel[:, 1] = angular_vel

    # ------------------------------------------------------------------
    # Reward
    # ------------------------------------------------------------------

    def _compute_rewards(self) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Compute reward, termination flags, and info dict.

        Reward components:
            1. Goal approach:  +1.0 * (prev_dist - curr_dist)
            2. Collision:      -10.0  (if LiDAR min < collision distance)
            3. Time penalty:   -0.01  per step
            4. Goal reached:   +50.0  (if dist < goal_reached_distance)

        Returns:
            (rewards, dones, info)
        """
        curr_dist = torch.norm(self.goal_pos - self.robot_pos, dim=-1)

        # 1 — goal approach
        r_approach = REWARD_GOAL_APPROACH * (self.prev_goal_dist - curr_dist)

        # 2 — collision check (minimum LiDAR reading)
        min_lidar, _ = self.lidar_scans.min(dim=-1)
        collided = min_lidar < COLLISION_DISTANCE
        r_collision = torch.where(
            collided,
            torch.tensor(REWARD_COLLISION, device=self.device),
            torch.tensor(0.0, device=self.device),
        )

        # 3 — time penalty
        r_time = torch.full((self.num_envs,), REWARD_TIME_PENALTY, device=self.device)

        # 4 — goal reached
        reached = curr_dist < GOAL_REACHED_DISTANCE
        r_goal = torch.where(
            reached,
            torch.tensor(REWARD_GOAL_REACHED, device=self.device),
            torch.tensor(0.0, device=self.device),
        )

        reward = r_approach + r_collision + r_time + r_goal

        # Termination
        timeout = self.step_count >= self.max_episode_steps
        done = collided | reached | timeout

        self.prev_goal_dist = curr_dist.clone()

        info: dict[str, torch.Tensor] = {
            "reward_approach": r_approach,
            "reward_collision": r_collision,
            "reward_time": r_time,
            "reward_goal": r_goal,
            "goal_reached": reached.float(),
            "collision": collided.float(),
            "episode_length": self.step_count.float(),
        }

        return reward, done, info

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def step(self, actions: torch.Tensor):  # noqa: ANN201
        """Execute one environment step.

        Args:
            actions: Tensor of shape ``(num_envs, 2)``.

        Returns:
            (obs, reward, done, info)
        """
        self._apply_actions(actions)
        self._simulate_lidar()
        self.step_count += 1

        reward, done, info = self._compute_rewards()
        self.episode_return += reward

        # Auto-reset finished environments
        reset_mask = done.nonzero(as_tuple=False).squeeze(-1)
        if reset_mask.numel() > 0:
            self._update_curriculum(info["goal_reached"][reset_mask])
            self._reset_envs(reset_mask)

        obs = self._get_observations()
        return obs, reward, done, info

    # ------------------------------------------------------------------
    # LiDAR simulation (simplified)
    # ------------------------------------------------------------------

    def _simulate_lidar(self) -> None:
        """Compute simplified 2-D LiDAR scans.

        Casts *LIDAR_NUM_RAYS* rays evenly spaced over 360 degrees and
        returns the nearest obstacle distance per ray. In a full Isaac Sim
        setup, the physics-based LiDAR sensor replaces this method.
        """
        angles = torch.linspace(
            0, 2 * math.pi, LIDAR_NUM_RAYS, device=self.device,
        ).unsqueeze(0)  # (1, 256)

        ray_dirs_x = torch.cos(self.robot_yaw.unsqueeze(-1) + angles)  # (N, 256)
        ray_dirs_y = torch.sin(self.robot_yaw.unsqueeze(-1) + angles)  # (N, 256)

        self.lidar_scans.fill_(LIDAR_MAX_RANGE)

        # Check distance to each obstacle
        for obs_idx in range(self.cfg.scene.num_obstacles):
            obs_pos = self.obstacle_positions[:, obs_idx, :]  # (N, 2)
            dx = obs_pos[:, 0:1] - self.robot_pos[:, 0:1]  # (N, 1)
            dy = obs_pos[:, 1:2] - self.robot_pos[:, 1:2]  # (N, 1)

            # Project onto each ray
            proj = dx * ray_dirs_x + dy * ray_dirs_y  # (N, 256)
            perp = torch.abs(-dx * ray_dirs_y + dy * ray_dirs_x)  # (N, 256)

            obstacle_radius = 0.5  # approximate obstacle radius in metres
            hit_mask = (proj > 0) & (perp < obstacle_radius)
            self.lidar_scans = torch.where(
                hit_mask & (proj < self.lidar_scans),
                proj,
                self.lidar_scans,
            )

        # Clamp to arena boundaries (simple wall detection)
        dist_to_walls = torch.stack(
            [
                self.robot_pos[:, 0] - ARENA_X_RANGE[0],
                ARENA_X_RANGE[1] - self.robot_pos[:, 0],
                self.robot_pos[:, 1] - ARENA_Y_RANGE[0],
                ARENA_Y_RANGE[1] - self.robot_pos[:, 1],
            ],
            dim=-1,
        )  # (N, 4)
        min_wall_dist = dist_to_walls.min(dim=-1, keepdim=True).values  # (N, 1)
        self.lidar_scans = torch.minimum(
            self.lidar_scans, min_wall_dist.expand_as(self.lidar_scans),
        )

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def _reset_envs(self, env_ids: torch.Tensor) -> None:
        """Reset specific environments by index."""
        n = env_ids.shape[0]

        # Randomise robot position near the centre
        self.robot_pos[env_ids, 0] = (torch.rand(n, device=self.device) - 0.5) * 4.0
        self.robot_pos[env_ids, 1] = (torch.rand(n, device=self.device) - 0.5) * 4.0
        self.robot_yaw[env_ids] = torch.rand(n, device=self.device) * 2 * math.pi
        self.robot_vel[env_ids] = 0.0

        # Goal position — distance determined by curriculum level
        goal_dist_min, goal_dist_max = CURRICULUM_BRACKETS[self._curriculum_level]
        goal_dist = (
            torch.rand(n, device=self.device) * (goal_dist_max - goal_dist_min) + goal_dist_min
        )
        goal_angle = torch.rand(n, device=self.device) * 2 * math.pi
        self.goal_pos[env_ids, 0] = self.robot_pos[env_ids, 0] + goal_dist * torch.cos(goal_angle)
        self.goal_pos[env_ids, 1] = self.robot_pos[env_ids, 1] + goal_dist * torch.sin(goal_angle)

        # Clamp goals inside arena
        self.goal_pos[env_ids, 0].clamp_(*ARENA_X_RANGE)
        self.goal_pos[env_ids, 1].clamp_(*ARENA_Y_RANGE)

        self.prev_goal_dist[env_ids] = torch.norm(
            self.goal_pos[env_ids] - self.robot_pos[env_ids], dim=-1,
        )

        # Randomise obstacle positions
        for obs_idx in range(self.cfg.scene.num_obstacles):
            self.obstacle_positions[env_ids, obs_idx, 0] = (
                torch.rand(n, device=self.device) * (ARENA_X_RANGE[1] - ARENA_X_RANGE[0])
                + ARENA_X_RANGE[0]
            )
            self.obstacle_positions[env_ids, obs_idx, 1] = (
                torch.rand(n, device=self.device) * (ARENA_Y_RANGE[1] - ARENA_Y_RANGE[0])
                + ARENA_Y_RANGE[0]
            )

        # Reset episode counters
        self.step_count[env_ids] = 0
        self.episode_return[env_ids] = 0.0

    def reset(self):  # noqa: ANN201
        """Reset all environments."""
        all_ids = torch.arange(self.num_envs, device=self.device)
        self._reset_envs(all_ids)
        return self._get_observations()

    # ------------------------------------------------------------------
    # Curriculum
    # ------------------------------------------------------------------

    def _update_curriculum(self, goal_reached: torch.Tensor) -> None:
        """Advance the curriculum level when the agent is successful enough."""
        if not self.cfg.enable_curriculum:
            return

        self._success_buffer.extend(goal_reached.cpu().tolist())
        if len(self._success_buffer) > self._success_window:
            self._success_buffer = self._success_buffer[-self._success_window:]

        if len(self._success_buffer) >= self._success_window:
            success_rate = sum(self._success_buffer) / len(self._success_buffer)
            if (
                success_rate >= self.cfg.curriculum_success_threshold
                and self._curriculum_level < len(CURRICULUM_BRACKETS) - 1
            ):
                self._curriculum_level += 1
                self._success_buffer.clear()
                logger.info(
                    "Curriculum advanced to level %d — goal dist range %s",
                    self._curriculum_level,
                    CURRICULUM_BRACKETS[self._curriculum_level],
                )
