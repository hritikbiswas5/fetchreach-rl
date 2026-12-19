import os
import gymnasium as gym
import gymnasium_robotics  # noqa: F401  (registers FetchReach-v4)


def test_fetch_reach_smoke():
    os.environ.setdefault("MUJOCO_GL", "egl")
    env = gym.make("FetchReach-v4", render_mode="rgb_array")
    obs, info = env.reset(seed=42)

    assert set(obs.keys()) == {"observation", "desired_goal", "achieved_goal"}

    for _ in range(5):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    frame = env.render()
    assert frame is not None and frame.ndim == 3
    env.close()
