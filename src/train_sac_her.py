import argparse
import os
from pathlib import Path
import yaml

import gymnasium as gym
import gymnasium_robotics  # noqa: F401
from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from domain_rand import DomainRandomizationWrapper


def make_env(
    env_id: str,
    seed: int,
    log_dir: Path | None = None,
    dr_cfg: dict | None = None,
):
    env = gym.make(env_id)
    if dr_cfg:
        env = DomainRandomizationWrapper(
            env,
            friction_scale=float(dr_cfg.get("friction_scale", 1.0)),
            mass_scale=float(dr_cfg.get("mass_scale", 1.0)),
            target_noise_std=float(dr_cfg.get("target_noise_std", 0.0)),
            seed=seed,
        )
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        env = Monitor(env, str(log_dir), info_keywords=("is_success",))
    env.reset(seed=seed)
    return env

def train_seed(cfg: dict, seed: int, device: str):
    set_random_seed(seed)
    run_dir = Path(cfg["output_dir"]) / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    train_env = make_env(cfg["env_id"], seed, run_dir / "train", dr_cfg=cfg.get("domain_rand"))
    eval_env = make_env(cfg["env_id"], seed + 1000, run_dir / "eval")

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(run_dir / "best_model"),
        log_path=str(run_dir),
        eval_freq=cfg["eval_freq"],
        n_eval_episodes=cfg["n_eval_episodes"],
        deterministic=True,
        render=False,
    )

    model = SAC(
        policy=cfg["sac"]["policy"],
        env=train_env,
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs=dict(
            n_sampled_goal=cfg["her"]["n_sampled_goal"],
            goal_selection_strategy=cfg["her"]["goal_selection_strategy"],
        ),
        learning_rate=cfg["sac"]["learning_rate"],
        buffer_size=cfg["sac"]["buffer_size"],
        learning_starts=cfg["sac"]["learning_starts"],
        batch_size=cfg["sac"]["batch_size"],
        tau=cfg["sac"]["tau"],
        gamma=cfg["sac"]["gamma"],
        ent_coef=cfg["sac"]["ent_coef"],
        train_freq=cfg["sac"]["train_freq"],
        gradient_steps=cfg["sac"]["gradient_steps"],
        policy_kwargs=cfg["sac"]["policy_kwargs"],
        seed=seed,
        device=device,
        verbose=1,
    )

    model.learn(
        total_timesteps=cfg["total_timesteps"],
        callback=eval_callback,
        progress_bar=False,
    )
    model.save(str(run_dir / "final_model"))

    train_env.close()
    eval_env.close()
    print(f"[seed {seed}] finished -> {run_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/sac_her.yaml")
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    os.environ.setdefault("MUJOCO_GL", "egl")
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    for seed in seeds:
        train_seed(cfg, seed, args.device)


if __name__ == "__main__":
    main()
