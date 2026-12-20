from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import gymnasium_robotics  # noqa: F401
import mujoco
import numpy as np
import yaml


@dataclass(frozen=True)
class JacobianConfig:
    site_name: str
    kp: float
    damping: float
    max_action: float
    action_scale: float
    gripper_action: float


class JacobianPseudoInverseController:
    """Damped least-squares Jacobian pseudo-inverse end-effector controller using mj_jac."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, cfg: JacobianConfig) -> None:
        self.model = model
        self.data = data
        self.cfg = cfg

        self.site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, cfg.site_name)
        if self.site_id == -1:
            raise ValueError(f"Site '{cfg.site_name}' not found in MuJoCo model.")

        self.body_id = int(self.model.site_bodyid[self.site_id])
        self._jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, self.model.nv), dtype=np.float64)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        """Compute normalized FetchReach action [dx, dy, dz, gripper] via mj_jac."""
        achieved = np.asarray(obs["achieved_goal"], dtype=np.float64)
        desired = np.asarray(obs["desired_goal"], dtype=np.float64)
        error = desired - achieved

        site_pos = self.data.site_xpos[self.site_id].copy()
        mujoco.mj_jac(self.model, self.data, self._jacp, self._jacr, site_pos, self.body_id)

        # Damped least-squares pseudo-inverse: J^+ = J^T (J J^T + lambda^2 I)^-1
        jjt = self._jacp @ self._jacp.T
        reg = (self.cfg.damping**2) * np.eye(3, dtype=np.float64)
        dq = self._jacp.T @ np.linalg.solve(jjt + reg, self.cfg.kp * error)

        # Map joint displacement back to Cartesian end-effector displacement
        dx = self._jacp @ dq
        norm_dx = dx / self.cfg.action_scale
        norm_dx = np.clip(norm_dx, -self.cfg.max_action, self.cfg.max_action)

        action = np.array(
            [norm_dx[0], norm_dx[1], norm_dx[2], self.cfg.gripper_action],
            dtype=np.float32,
        )
        return action


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def evaluate(cfg: dict[str, Any], n_episodes: int, seed: int) -> dict[str, float]:
    env = gym.make(cfg["env_id"])
    unwrapped = env.unwrapped
    ctrl_cfg = JacobianConfig(
        site_name=cfg["site_name"],
        kp=float(cfg["controller"]["kp"]),
        damping=float(cfg["controller"]["damping"]),
        max_action=float(cfg["controller"]["max_action"]),
        action_scale=float(cfg["controller"]["action_scale"]),
        gripper_action=float(cfg["controller"]["gripper_action"]),
    )
    controller = JacobianPseudoInverseController(unwrapped.model, unwrapped.data, ctrl_cfg)

    successes: list[float] = []
    steps_to_reach: list[int] = []
    smoothness_scores: list[float] = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        prev_action: np.ndarray | None = None
        action_deltas: list[float] = []
        reached_step: int | None = None
        ep_success = 0.0

        for step in range(1, int(cfg["max_steps"]) + 1):
            action = controller.act(obs)
            if prev_action is not None:
                action_deltas.append(float(np.linalg.norm(action - prev_action)))
            prev_action = action

            obs, _, terminated, truncated, info = env.step(action)
            if info.get("is_success", 0.0) > 0.5 and reached_step is None:
                reached_step = step
                ep_success = 1.0
            if terminated or truncated:
                break

        successes.append(ep_success)
        if reached_step is not None:
            steps_to_reach.append(reached_step)
        if action_deltas:
            smoothness_scores.append(float(np.mean(action_deltas)))

    env.close()
    return {
        "success_rate": float(np.mean(successes)),
        "success_std": float(np.std(successes)),
        "time_to_reach_mean": float(np.mean(steps_to_reach)) if steps_to_reach else float("nan"),
        "smoothness_mean": float(np.mean(smoothness_scores)) if smoothness_scores else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Jacobian pseudo-inverse baseline.")
    parser.add_argument("--config", type=str, default="configs/jacobian.yaml")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    n_episodes = args.episodes if args.episodes is not None else int(cfg["n_eval_episodes"])
    seed = args.seed if args.seed is not None else int(cfg["seed"])

    metrics = evaluate(cfg, n_episodes=n_episodes, seed=seed)
    print(
        f"Jacobian baseline ({n_episodes} eps) | "
        f"success={metrics['success_rate']:.3f} ± {metrics['success_std']:.3f} | "
        f"time_to_reach={metrics['time_to_reach_mean']:.2f} steps | "
        f"smoothness={metrics['smoothness_mean']:.4f}"
    )


if __name__ == "__main__":
    main()