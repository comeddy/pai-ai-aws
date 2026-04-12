"""PPO Training for AMR Navigation Policy.

Uses Isaac Lab + RSL_RL framework for massively parallel RL training.

Usage:
    python lab/training/navigation_train.py --num-envs 512 --max-iterations 1000
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)

# ---------------------------------------------------------------------------
# Try to import heavy dependencies; provide stubs for linting outside runtime.
# ---------------------------------------------------------------------------
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.distributions import Normal
    from torch.utils.tensorboard import SummaryWriter

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from navigation_env import WarehouseNavEnv, WarehouseNavEnvCfg  # type: ignore[import]

    ENV_AVAILABLE = True
except ImportError:
    ENV_AVAILABLE = False


# ---------------------------------------------------------------------------
# PPO configuration
# ---------------------------------------------------------------------------

@dataclass
class PPOConfig:
    """Hyperparameters for Proximal Policy Optimisation."""

    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    num_epochs: int = 5
    num_mini_batches: int = 4
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    target_kl: float | None = 0.02  # early stopping on KL divergence

    # Rollout
    steps_per_rollout: int = 64  # steps collected before each update


# ---------------------------------------------------------------------------
# Actor-Critic network
# ---------------------------------------------------------------------------

class ActorCritic(nn.Module):
    """Simple MLP actor-critic for continuous action spaces.

    Architecture:
        - Shared feature extractor: 260 -> 256 -> 128
        - Actor head (policy):  128 -> 64 -> 2 (mean) + learnable log_std
        - Critic head (value):  128 -> 64 -> 1
    """

    def __init__(self, obs_dim: int = 260, act_dim: int = 2) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
        )
        self.actor_mean = nn.Sequential(
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Linear(64, act_dim),
            nn.Tanh(),  # bound actions to [-1, 1]
        )
        self.actor_log_std = nn.Parameter(torch.zeros(act_dim))

        self.critic = nn.Sequential(
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Linear(64, 1),
        )

    def forward(self, obs: torch.Tensor):  # noqa: ANN201
        features = self.shared(obs)
        action_mean = self.actor_mean(features)
        value = self.critic(features).squeeze(-1)
        return action_mean, value

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample or compute log-probability for an action.

        Returns (action, log_prob, entropy, value).
        """
        features = self.shared(obs)
        action_mean = self.actor_mean(features)
        action_std = self.actor_log_std.exp().expand_as(action_mean)
        dist = Normal(action_mean, action_std)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(features).squeeze(-1)

        return action, log_prob, entropy, value


# ---------------------------------------------------------------------------
# Rollout buffer
# ---------------------------------------------------------------------------

class RolloutBuffer:
    """Fixed-size buffer for storing rollout transitions."""

    def __init__(self, num_steps: int, num_envs: int, obs_dim: int, act_dim: int, device: str):
        self.num_steps = num_steps
        self.num_envs = num_envs
        self.device = device

        self.observations = torch.zeros((num_steps, num_envs, obs_dim), device=device)
        self.actions = torch.zeros((num_steps, num_envs, act_dim), device=device)
        self.log_probs = torch.zeros((num_steps, num_envs), device=device)
        self.rewards = torch.zeros((num_steps, num_envs), device=device)
        self.dones = torch.zeros((num_steps, num_envs), device=device)
        self.values = torch.zeros((num_steps, num_envs), device=device)

        # Computed after rollout
        self.advantages = torch.zeros((num_steps, num_envs), device=device)
        self.returns = torch.zeros((num_steps, num_envs), device=device)

        self.ptr = 0

    def add(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        log_prob: torch.Tensor,
        reward: torch.Tensor,
        done: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        self.observations[self.ptr] = obs
        self.actions[self.ptr] = action
        self.log_probs[self.ptr] = log_prob
        self.rewards[self.ptr] = reward
        self.dones[self.ptr] = done.float()
        self.values[self.ptr] = value
        self.ptr += 1

    def compute_gae(self, next_value: torch.Tensor, gamma: float, gae_lambda: float) -> None:
        """Compute Generalized Advantage Estimation."""
        last_gae = torch.zeros(self.num_envs, device=self.device)
        for t in reversed(range(self.num_steps)):
            if t == self.num_steps - 1:
                next_val = next_value
            else:
                next_val = self.values[t + 1]
            next_non_terminal = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_val * next_non_terminal - self.values[t]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            self.advantages[t] = last_gae

        self.returns = self.advantages + self.values

    def get_batches(self, num_mini_batches: int):
        """Yield mini-batch indices for PPO update."""
        total = self.num_steps * self.num_envs
        batch_size = total // num_mini_batches
        indices = torch.randperm(total, device=self.device)

        flat_obs = self.observations.reshape(-1, self.observations.shape[-1])
        flat_actions = self.actions.reshape(-1, self.actions.shape[-1])
        flat_log_probs = self.log_probs.reshape(-1)
        flat_advantages = self.advantages.reshape(-1)
        flat_returns = self.returns.reshape(-1)

        for start in range(0, total, batch_size):
            end = start + batch_size
            idx = indices[start:end]
            yield (
                flat_obs[idx],
                flat_actions[idx],
                flat_log_probs[idx],
                flat_advantages[idx],
                flat_returns[idx],
            )

    def reset(self) -> None:
        self.ptr = 0


# ---------------------------------------------------------------------------
# S3 upload helper
# ---------------------------------------------------------------------------

def upload_to_s3(local_path: str, s3_bucket: str, s3_key: str) -> None:
    """Upload a local file to S3."""
    try:
        import boto3
        s3 = boto3.client("s3")
        s3.upload_file(local_path, s3_bucket, s3_key)
        logger.info("Uploaded %s -> s3://%s/%s", local_path, s3_bucket, s3_key)
    except Exception as exc:
        logger.error("S3 upload failed: %s", exc)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(args: argparse.Namespace) -> None:
    """Run PPO training with massively parallel environments."""
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required for training")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    ppo_cfg = PPOConfig(lr=args.lr)

    # --- Environment --------------------------------------------------------
    env_cfg = WarehouseNavEnvCfg(num_envs=args.num_envs)
    env = WarehouseNavEnv(env_cfg)
    obs = env.reset()

    obs_dim = env_cfg.obs_dim   # 260
    act_dim = env_cfg.act_dim   # 2

    logger.info(
        "Environment ready — %d parallel envs, obs=%d, act=%d",
        args.num_envs, obs_dim, act_dim,
    )

    # --- Model & Optimiser --------------------------------------------------
    model = ActorCritic(obs_dim, act_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=ppo_cfg.lr, eps=1e-5)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info("ActorCritic model — %s parameters", f"{total_params:,}")

    # --- TensorBoard --------------------------------------------------------
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = output_dir / "tensorboard"
    tb_dir.mkdir(exist_ok=True)
    writer = SummaryWriter(log_dir=str(tb_dir))

    # --- Rollout buffer -----------------------------------------------------
    buffer = RolloutBuffer(
        num_steps=ppo_cfg.steps_per_rollout,
        num_envs=args.num_envs,
        obs_dim=obs_dim,
        act_dim=act_dim,
        device=device,
    )

    # --- Training metrics ---------------------------------------------------
    global_step = 0
    episode_returns: list[float] = []
    episode_lengths: list[float] = []
    episode_successes: list[float] = []

    logger.info("Starting PPO training — %d iterations", args.max_iterations)
    training_start = time.time()

    for iteration in range(1, args.max_iterations + 1):
        iter_start = time.time()

        # ---- Collect rollouts -----------------------------------------------
        model.eval()
        buffer.reset()

        for step in range(ppo_cfg.steps_per_rollout):
            with torch.no_grad():
                obs_t = obs if isinstance(obs, torch.Tensor) else torch.tensor(obs, device=device, dtype=torch.float32)
                action, log_prob, _, value = model.get_action_and_value(obs_t)

            next_obs, reward, done, info = env.step(action)
            buffer.add(obs_t, action, log_prob, reward, done, value)
            obs = next_obs
            global_step += args.num_envs

            # Track completed episodes
            if "goal_reached" in info:
                done_mask = done.bool()
                if done_mask.any():
                    episode_successes.extend(
                        info["goal_reached"][done_mask].cpu().tolist()
                    )
                    episode_lengths.extend(
                        info["episode_length"][done_mask].cpu().tolist()
                    )

        # Bootstrap value for GAE
        with torch.no_grad():
            obs_t = obs if isinstance(obs, torch.Tensor) else torch.tensor(obs, device=device, dtype=torch.float32)
            _, next_value = model(obs_t)

        buffer.compute_gae(next_value, ppo_cfg.gamma, ppo_cfg.gae_lambda)

        # ---- PPO Update -----------------------------------------------------
        model.train()
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy_loss = 0.0
        num_updates = 0

        for _epoch in range(ppo_cfg.num_epochs):
            approx_kl_divs: list[float] = []

            for mb_obs, mb_actions, mb_old_log_probs, mb_advantages, mb_returns in buffer.get_batches(
                ppo_cfg.num_mini_batches,
            ):
                _, new_log_probs, entropy, new_values = model.get_action_and_value(
                    mb_obs, mb_actions,
                )

                # Normalise advantages
                adv = mb_advantages
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                # Policy loss (clipped surrogate)
                ratio = torch.exp(new_log_probs - mb_old_log_probs)
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - ppo_cfg.clip_epsilon, 1.0 + ppo_cfg.clip_epsilon) * adv
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                value_loss = 0.5 * ((new_values - mb_returns) ** 2).mean()

                # Entropy bonus
                entropy_loss = -entropy.mean()

                loss = (
                    policy_loss
                    + ppo_cfg.value_loss_coef * value_loss
                    + ppo_cfg.entropy_coef * entropy_loss
                )

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), ppo_cfg.max_grad_norm)
                optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy_loss += entropy_loss.item()
                num_updates += 1

                # KL divergence for early stopping
                with torch.no_grad():
                    approx_kl = (mb_old_log_probs - new_log_probs).mean().item()
                    approx_kl_divs.append(approx_kl)

            # Early stopping on KL divergence
            if ppo_cfg.target_kl is not None and np.mean(approx_kl_divs) > ppo_cfg.target_kl:
                logger.debug("Early stopping at epoch %d — KL=%.4f", _epoch, np.mean(approx_kl_divs))
                break

        avg_policy_loss = total_policy_loss / max(num_updates, 1)
        avg_value_loss = total_value_loss / max(num_updates, 1)
        avg_entropy = -total_entropy_loss / max(num_updates, 1)
        iter_elapsed = time.time() - iter_start

        # ---- Logging -------------------------------------------------------
        mean_reward = buffer.rewards.sum(dim=0).mean().item()
        success_rate = (
            np.mean(episode_successes[-100:]) if episode_successes else 0.0
        )
        mean_ep_len = (
            np.mean(episode_lengths[-100:]) if episode_lengths else 0.0
        )

        writer.add_scalar("train/reward", mean_reward, global_step)
        writer.add_scalar("train/policy_loss", avg_policy_loss, global_step)
        writer.add_scalar("train/value_loss", avg_value_loss, global_step)
        writer.add_scalar("train/entropy", avg_entropy, global_step)
        writer.add_scalar("train/success_rate", success_rate, global_step)
        writer.add_scalar("train/episode_length", mean_ep_len, global_step)
        writer.add_scalar("train/learning_rate", ppo_cfg.lr, global_step)

        if iteration % 10 == 0 or iteration == 1:
            logger.info(
                "Iter %04d/%04d | reward=%.2f | success=%.2f | ep_len=%.0f | "
                "p_loss=%.4f | v_loss=%.4f | ent=%.4f | %.1fs",
                iteration,
                args.max_iterations,
                mean_reward,
                success_rate,
                mean_ep_len,
                avg_policy_loss,
                avg_value_loss,
                avg_entropy,
                iter_elapsed,
            )

        # ---- Checkpoints ---------------------------------------------------
        if iteration % args.checkpoint_interval == 0:
            ckpt_path = output_dir / f"checkpoint_{iteration:05d}.pth"
            torch.save(
                {
                    "iteration": iteration,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "ppo_config": asdict(ppo_cfg),
                    "global_step": global_step,
                },
                str(ckpt_path),
            )
            logger.info("Checkpoint saved: %s", ckpt_path)

    training_elapsed = time.time() - training_start
    logger.info("Training complete — %.1f s total", training_elapsed)

    # --- Save final model ---------------------------------------------------
    final_pth = output_dir / "final_policy.pth"
    torch.save(model.state_dict(), str(final_pth))
    logger.info("Saved final PyTorch model: %s", final_pth)

    # --- ONNX export --------------------------------------------------------
    onnx_path = output_dir / "final_policy.onnx"
    model.eval()
    dummy_obs = torch.randn(1, obs_dim, device=device)
    torch.onnx.export(
        model,
        dummy_obs,
        str(onnx_path),
        input_names=["observation"],
        output_names=["action_mean", "value"],
        dynamic_axes={
            "observation": {0: "batch"},
            "action_mean": {0: "batch"},
            "value": {0: "batch"},
        },
        opset_version=17,
    )
    logger.info("ONNX export complete: %s", onnx_path)

    # --- Save training summary ----------------------------------------------
    summary = {
        "total_iterations": args.max_iterations,
        "total_steps": global_step,
        "training_time_seconds": training_elapsed,
        "final_success_rate": float(success_rate),
        "final_mean_reward": float(mean_reward),
        "ppo_config": asdict(ppo_cfg),
    }
    summary_path = output_dir / "training_summary.json"
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    logger.info("Training summary: %s", summary_path)

    # --- S3 upload ----------------------------------------------------------
    if args.s3_bucket:
        s3_prefix = f"models/navigation/{time.strftime('%Y%m%d-%H%M%S')}"
        upload_to_s3(str(final_pth), args.s3_bucket, f"{s3_prefix}/final_policy.pth")
        upload_to_s3(str(onnx_path), args.s3_bucket, f"{s3_prefix}/final_policy.onnx")
        upload_to_s3(str(summary_path), args.s3_bucket, f"{s3_prefix}/training_summary.json")
        logger.info("Models uploaded to s3://%s/%s/", args.s3_bucket, s3_prefix)

    writer.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PPO training for AMR navigation policy",
    )
    parser.add_argument(
        "--num-envs", type=int, default=512,
        help="Number of parallel environments",
    )
    parser.add_argument(
        "--max-iterations", type=int, default=1000,
        help="Maximum training iterations",
    )
    parser.add_argument(
        "--lr", type=float, default=3e-4,
        help="Learning rate",
    )
    parser.add_argument(
        "--checkpoint-interval", type=int, default=100,
        help="Save checkpoint every N iterations",
    )
    parser.add_argument(
        "--output-dir", type=str, default="./outputs/navigation",
        help="Directory for outputs (checkpoints, ONNX, logs)",
    )
    parser.add_argument(
        "--s3-bucket", type=str, default="",
        help="S3 bucket for uploading final model (empty to skip)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    logger.info("PPO Navigation Training — config: %s", vars(args))
    train(args)
