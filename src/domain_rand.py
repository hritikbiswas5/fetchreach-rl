from __future__ import annotations

import gymnasium as gym
import numpy as np


class DomainRandomizationWrapper(gym.Wrapper):
    """Applies configurable friction, mass, and target-goal noise."""

    def __init__(
        self,
        env: gym.Env,
        friction_scale: float = 1.0,
        mass_scale: float = 1.0,
        target_noise_std: float = 0.0,
        seed: int = 0,
    ) -> None:
        super().__init__(env)
        self.friction_scale = friction_scale
        self.mass_scale = mass_scale
        self.target_noise_std = target_noise_std
        self._rng = np.random.default_rng(seed)

        model = self.env.unwrapped.model
        self._base_friction = model.geom_friction.copy()
        self._base_mass = model.body_mass.copy()
        self._apply_physics()

    def _apply_physics(self) -> None:
        model = self.env.unwrapped.model
        model.geom_friction[:] = self._base_friction * self.friction_scale
        model.body_mass[:] = self._base_mass * self.mass_scale

    def _add_noise(self, obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self.target_noise_std <= 0.0:
            return obs
        noisy = dict(obs)
        noise = self._rng.normal(0.0, self.target_noise_std, size=obs["desired_goal"].shape)
        noisy["desired_goal"] = (obs["desired_goal"] + noise).astype(np.float32)
        return noisy

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._apply_physics()
        return self._add_noise(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._add_noise(obs), reward, terminated, truncated, info