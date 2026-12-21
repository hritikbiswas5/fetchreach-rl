import argparse
from pathlib import Path
import numpy as np
import mujoco
import imageio
import gymnasium as gym
import gymnasium_robotics  # noqa: F401
from stable_baselines3 import SAC


def record_smooth(
    model_path: str,
    out_path: str,
    episodes: int = 8,
    max_steps: int = 12,
    render_every_substep: int = 2,
    fps: int = 60,
    width: int = 720,
    height: int = 720,
    seed: int = 0,
):
    env = gym.make(
        "FetchReach-v4",
        render_mode="rgb_array",
        width=width,
        height=height,
    )
    model = SAC.load(model_path, env=env, device="cpu", custom_objects={"buffer_size": 1})

    uw = env.unwrapped
    n_substeps = uw.n_substeps  # 20 in FetchReach-v4

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        out_path,
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=1,
        output_params=["-movflags", "+faststart", "-crf", "18"],
    )

    count = 0
    obs, _ = env.reset(seed=seed)
    try:
        for ep in range(episodes):
            for _ in range(max_steps):
                action, _ = model.predict(obs, deterministic=True)
                # Apply the RL action via the env's action helper, then step physics one substep at a time
                action = np.clip(action, env.action_space.low, env.action_space.high)
                uw._set_action(action)
                for sub in range(n_substeps):
                    mujoco.mj_step(uw.model, uw.data)
                    uw._step_callback()
                    if sub % render_every_substep == 0:
                        writer.append_data(env.render())
                        count += 1
                obs = uw._get_obs()
            obs, _ = env.reset(seed=seed + ep + 1)
    finally:
        writer.close()
        env.close()

    print(f"Saved {count} frames ({count/fps:.1f}s @ {fps} fps) -> {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="outputs/sac_her_baseline/seed_0/best_model/best_model.zip")
    p.add_argument("--out", default="outputs/portfolio_smooth_60fps.mp4")
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=12)
    p.add_argument("--every", type=int, default=2, help="Render every Nth physics substep")
    p.add_argument("--fps", type=int, default=60)
    p.add_argument("--size", type=int, default=720)
    args = p.parse_args()
    record_smooth(args.model, args.out, args.episodes, args.max_steps, args.every, args.fps, args.size, args.size)