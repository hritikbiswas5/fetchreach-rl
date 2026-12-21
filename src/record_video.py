import argparse
import os
from pathlib import Path
import gymnasium as gym
import gymnasium_robotics  # noqa: F401
import imageio
from stable_baselines3 import SAC


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--env-id", type=str, default="FetchReach-v4")
    parser.add_argument("--out", type=str, default="outputs/seed_0_demo.mp4")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.environ.setdefault("MUJOCO_GL", "egl")
    env = gym.make(args.env_id, render_mode="rgb_array")
    model = SAC.load(
    args.model,
    env=env,
    device="cpu",
    custom_objects={"buffer_size": 1},
    )

    obs, info = env.reset(seed=args.seed)
    frames = []
    for _ in range(args.steps):
        frames.append(env.render())
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()
    env.close()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(out_path), frames, fps=25)
    print(f"Saved {len(frames)} frames -> {out_path}")


if __name__ == "__main__":
    main()