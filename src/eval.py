from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import gymnasium_robotics  # noqa: F401
import numpy as np
import yaml
from stable_baselines3 import SAC

from domain_rand import DomainRandomizationWrapper
from jacobian_controller import JacobianConfig, JacobianPseudoInverseController


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "ci95": float("nan")}
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    ci95 = float(1.96 * std / np.sqrt(arr.size)) if arr.size > 1 else 0.0
    return {"mean": mean, "std": std, "ci95": ci95}


def rollout(
    env: gym.Env,
    policy_fn: Callable[[dict[str, np.ndarray]], np.ndarray],
    n_episodes: int,
    max_steps: int,
    seed: int,
) -> dict[str, float]:
    successes: list[float] = []
    steps_to_reach: list[float] = []
    smoothness: list[float] = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        prev_action: np.ndarray | None = None
        deltas: list[float] = []
        reached_step: int | None = None
        ep_success = 0.0

        for step in range(1, max_steps + 1):
            action = policy_fn(obs)
            if prev_action is not None:
                deltas.append(float(np.linalg.norm(action - prev_action)))
            prev_action = action

            obs, _, terminated, truncated, info = env.step(action)
            if info.get("is_success", 0.0) > 0.5 and reached_step is None:
                reached_step = step
                ep_success = 1.0
            if terminated or truncated:
                break

        successes.append(ep_success)
        if reached_step is not None:
            steps_to_reach.append(float(reached_step))
        if deltas:
            smoothness.append(float(np.mean(deltas)))

    return {
        "success_rate": float(np.mean(successes)),
        "time_to_reach": float(np.mean(steps_to_reach)) if steps_to_reach else float("nan"),
        "smoothness": float(np.mean(smoothness)) if smoothness else float("nan"),
    }


def make_env(
    env_id: str,
    friction_scale: float,
    mass_scale: float,
    target_noise_std: float,
    seed: int,
) -> DomainRandomizationWrapper:
    base_env = gym.make(env_id)
    return DomainRandomizationWrapper(
        base_env,
        friction_scale=friction_scale,
        mass_scale=mass_scale,
        target_noise_std=target_noise_std,
        seed=seed,
    )


def build_conditions(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    rand_cfg = cfg["randomization"]
    conditions: list[dict[str, Any]] = []

    for f_scale in rand_cfg["friction_scales"]:
        conditions.append(
            {
                "factor": "friction",
                "magnitude": float(f_scale),
                "friction_scale": float(f_scale),
                "mass_scale": 1.0,
                "target_noise_std": 0.0,
            }
        )
    for m_scale in rand_cfg["mass_scales"]:
        conditions.append(
            {
                "factor": "mass",
                "magnitude": float(m_scale),
                "friction_scale": 1.0,
                "mass_scale": float(m_scale),
                "target_noise_std": 0.0,
            }
        )
    for noise_std in rand_cfg["target_noise_stds"]:
        conditions.append(
            {
                "factor": "target_noise",
                "magnitude": float(noise_std),
                "friction_scale": 1.0,
                "mass_scale": 1.0,
                "target_noise_std": float(noise_std),
            }
        )
    return conditions


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SAC+HER vs Jacobian under domain randomization.")
    parser.add_argument("--config", type=str, default="configs/eval.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    jac_cfg_raw = load_yaml(cfg["jacobian_config"])
    env_id = str(cfg["env_id"])
    seeds = [int(s) for s in cfg["seeds"]]
    n_episodes = int(cfg["n_eval_episodes"])
    max_steps = int(cfg["max_steps"])
    sac_dir = Path(cfg["sac_model_dir"])
    sac_subpath = str(cfg["sac_model_subpath"])

    jac_cfg = JacobianConfig(
        site_name=str(jac_cfg_raw["site_name"]),
        kp=float(jac_cfg_raw["controller"]["kp"]),
        damping=float(jac_cfg_raw["controller"]["damping"]),
        max_action=float(jac_cfg_raw["controller"]["max_action"]),
        action_scale=float(jac_cfg_raw["controller"]["action_scale"]),
        gripper_action=float(jac_cfg_raw["controller"]["gripper_action"]),
    )

    conditions = build_conditions(cfg)
    dummy_env = gym.make(env_id)
    sac_models = {}
    for seed in seeds:
        print(f"Loading SAC model seed_{seed}...", flush=True)
        sac_models[seed] = SAC.load(
            str(sac_dir / f"seed_{seed}" / sac_subpath),
            env=dummy_env,
            device="cpu",
            custom_objects={"buffer_size": 1},
        )
    dummy_env.close()
    print("All models loaded. Starting sweep...\n", flush=True)

    results: dict[str, Any] = {"config": cfg, "conditions": []}

    print(
        f"{'Factor':<13} {'Mag':>6} | "
        f"{'SAC+HER Success':>20} {'Time':>7} {'Smooth':>7} | "
        f"{'Jacobian Success':>20} {'Time':>7} {'Smooth':>7}"
    )
    print("-" * 102)

    metrics_cache: dict[tuple[float, float, float], tuple[list[dict[str, float]], list[dict[str, float]]]] = {}
    for cond_idx, cond in enumerate(conditions, start=1):
        cond_key = (
            cond["friction_scale"],
            cond["mass_scale"],
            cond["target_noise_std"],
        )
        if cond_key in metrics_cache:
            sac_metrics, jac_metrics = metrics_cache[cond_key]
            print(
                f"[{cond_idx}/{len(conditions)}] {cond['factor']}={cond['magnitude']:.2f} "
                f"(identical condition already evaluated; reusing results)",
                flush=True,
            )
        else:
            print(
                f"[{cond_idx}/{len(conditions)}] Evaluating {cond['factor']}={cond['magnitude']:.2f} "
                f"(friction={cond['friction_scale']}, mass={cond['mass_scale']}, "
                f"target_noise={cond['target_noise_std']})...",
                flush=True,
            )
            sac_metrics = []
            jac_metrics = []

            for seed in seeds:
                print(
                    f"  [{cond_idx}/{len(conditions)}] seed {seed}: SAC+HER...",
                    flush=True,
                )
                # --- SAC + HER ---
                env_sac = make_env(
                    env_id,
                    cond["friction_scale"],
                    cond["mass_scale"],
                    cond["target_noise_std"],
                    seed=seed,
                )
                model = sac_models[seed]
                sac_res = rollout(
                    env_sac,
                    lambda obs, m=model: m.predict(obs, deterministic=True)[0],
                    n_episodes=n_episodes,
                    max_steps=max_steps,
                    seed=seed * 1000,
                )
                sac_metrics.append(sac_res)
                env_sac.close()

                print(
                    f"  [{cond_idx}/{len(conditions)}] seed {seed}: Jacobian...",
                    flush=True,
                )
                # --- Jacobian Pseudo-Inverse ---
                env_jac = make_env(
                    env_id,
                    cond["friction_scale"],
                    cond["mass_scale"],
                    cond["target_noise_std"],
                    seed=seed,
                )
                controller = JacobianPseudoInverseController(
                    env_jac.unwrapped.model, env_jac.unwrapped.data, jac_cfg
                )
                jac_res = rollout(
                    env_jac,
                    controller.act,
                    n_episodes=n_episodes,
                    max_steps=max_steps,
                    seed=seed * 1000,
                )
                jac_metrics.append(jac_res)
                env_jac.close()

            metrics_cache[cond_key] = (sac_metrics, jac_metrics)

        sac_summary = {
            k: summarize([m[k] for m in sac_metrics])
            for k in ("success_rate", "time_to_reach", "smoothness")
        }
        jac_summary = {
            k: summarize([m[k] for m in jac_metrics])
            for k in ("success_rate", "time_to_reach", "smoothness")
        }

        results["conditions"].append(
            {
                "factor": cond["factor"],
                "magnitude": cond["magnitude"],
                "sac_her": {"per_seed": sac_metrics, "summary": sac_summary},
                "jacobian": {"per_seed": jac_metrics, "summary": jac_summary},
            }
        )

        print(
            f"{cond['factor']:<13} {cond['magnitude']:>6.2f} | "
            f"{sac_summary['success_rate']['mean']:.3f} ± {sac_summary['success_rate']['std']:.3f} ({sac_summary['success_rate']['ci95']:.3f}) "
            f"{sac_summary['time_to_reach']['mean']:>7.2f} {sac_summary['smoothness']['mean']:>7.4f} | "
            f"{jac_summary['success_rate']['mean']:.3f} ± {jac_summary['success_rate']['std']:.3f} ({jac_summary['success_rate']['ci95']:.3f}) "
            f"{jac_summary['time_to_reach']['mean']:>7.2f} {jac_summary['smoothness']['mean']:>7.4f}",
            flush=True,
        )

    out_path = Path(cfg["output_json"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full sweep results -> {out_path}")


if __name__ == "__main__":
    main()