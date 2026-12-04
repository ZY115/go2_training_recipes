from __future__ import annotations

import torch
from abc import ABC, abstractmethod
from tensordict import TensorDict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import gymnasium as gym
    from isaaclab.envs import DirectRLEnv, ManagerBasedRLEnv


class VecEnv(ABC):


    num_envs: int


    num_actions: int


    max_episode_length: int | torch.Tensor


    episode_length_buf: torch.Tensor


    device: torch.device | str


    cfg: dict | object


    @abstractmethod
    def get_observations(self) -> TensorDict:


        raise NotImplementedError

    @abstractmethod
    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:


        raise NotImplementedError


class RslRlVecEnvWrapper(VecEnv):


    def __init__(
        self,
        env: ManagerBasedRLEnv | DirectRLEnv,
        clip_actions: float | None = None,
        clip_rewards: float | None = None,
    ) -> None:

        import gymnasium as gym
        from isaaclab.envs import DirectRLEnv, ManagerBasedRLEnv

        if not isinstance(env.unwrapped, (ManagerBasedRLEnv, DirectRLEnv)):
            raise ValueError(
                "The environment must inherit from ManagerBasedRLEnv or DirectRLEnv. "
                f"Received environment type: {type(env)}"
            )

        self.env = env
        self.clip_actions = clip_actions
        if clip_rewards is not None and clip_rewards <= 0.0:
            raise ValueError(f"clip_rewards must be positive or None. Received: {clip_rewards}")
        self.clip_rewards = clip_rewards
        self.num_envs = self.unwrapped.num_envs
        self.device = self.unwrapped.device
        self.max_episode_length = self.unwrapped.max_episode_length

        if hasattr(self.unwrapped, "action_manager"):
            self.num_actions = self.unwrapped.action_manager.total_action_dim
        else:
            self.num_actions = gym.spaces.flatdim(self.unwrapped.single_action_space)

        self._modify_action_space()
        self.env.reset()

    def __str__(self) -> str:

        return f"<{type(self).__name__}{self.env}>"

    def __repr__(self) -> str:

        return str(self)

    @property
    def cfg(self) -> object:

        return self.unwrapped.cfg

    @property
    def render_mode(self) -> str | None:

        return self.env.render_mode

    @property
    def observation_space(self) -> gym.Space:

        return self.env.observation_space

    @property
    def action_space(self) -> gym.Space:

        return self.env.action_space

    @classmethod
    def class_name(cls) -> str:

        return cls.__name__

    @property
    def unwrapped(self) -> ManagerBasedRLEnv | DirectRLEnv:

        return self.env.unwrapped

    @property
    def episode_length_buf(self) -> torch.Tensor:

        return self.unwrapped.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor) -> None:

        self.unwrapped.episode_length_buf = value

    def seed(self, seed: int = -1) -> int:

        return self.unwrapped.seed(seed)

    def reset(self) -> tuple[TensorDict, dict]:

        obs_dict, extras = self.env.reset()
        return TensorDict(obs_dict, batch_size=[self.num_envs]), extras

    def get_observations(self) -> TensorDict:

        if hasattr(self.unwrapped, "observation_manager"):
            obs_dict = self.unwrapped.observation_manager.compute()
        else:
            obs_dict = self.unwrapped._get_observations()
        return TensorDict(obs_dict, batch_size=[self.num_envs])

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:

        if self.clip_actions is not None:
            actions = torch.clamp(actions, -self.clip_actions, self.clip_actions)

        obs_dict, rewards, terminated, truncated, extras = self.env.step(actions)
        obs = TensorDict(obs_dict, batch_size=[self.num_envs])


        invalid_mask, invalid_sources = self._find_nonfinite_envs(obs, rewards)


        extras = extras.copy()
        extras["log"] = extras.get("log", {}).copy()
        extras["log"]["Episode_Termination/non_finite"] = invalid_mask.float().mean()

        if invalid_mask.any().item():
            invalid_env_ids = invalid_mask.nonzero(as_tuple=False).squeeze(-1)
            source_summary = ", ".join(
                f"{name}={int(source_mask.sum().item())}"
                for name, source_mask in invalid_sources.items()
                if source_mask.any().item()
            )
            displayed_ids = invalid_env_ids[:16].tolist()
            id_suffix = "..." if len(invalid_env_ids) > len(displayed_ids) else ""
            print(
                f"[WARNING] Non-finite environment output; resetting {len(invalid_env_ids)} env(s). "
                f"env_ids={displayed_ids}{id_suffix}; sources: {source_summary}"
            )

            rewards = rewards.clone()
            rewards[invalid_mask] = 0.0
            terminated = terminated.clone()
            terminated[invalid_mask] = True
            truncated = truncated.clone()
            truncated[invalid_mask] = False


            try:
                reset_obs_dict, _ = self.unwrapped.reset(env_ids=invalid_env_ids)
            except TypeError as error:
                raise RuntimeError(
                    "Partial reset after a non-finite output requires an environment whose reset() "
                    "method accepts env_ids."
                ) from error
            self._request_hard_reset(invalid_env_ids)
            reset_obs = TensorDict(reset_obs_dict, batch_size=[self.num_envs])
            obs = obs.clone()
            obs[invalid_env_ids] = reset_obs[invalid_env_ids]


            for _, value in obs.items(include_nested=True, leaves_only=True):
                if value.is_floating_point() or value.is_complex():
                    value[invalid_env_ids] = torch.nan_to_num(
                        value[invalid_env_ids], nan=0.0, posinf=0.0, neginf=0.0
                    )

        if self.clip_rewards is not None:
            reward_clip_mask = torch.isfinite(rewards) & (torch.abs(rewards) > self.clip_rewards)
            extras["log"]["Diagnostics/reward_clip_fraction"] = reward_clip_mask.float().mean()
            rewards = torch.clamp(rewards, -self.clip_rewards, self.clip_rewards)

        dones = (terminated | truncated).to(dtype=torch.long)
        if not self.unwrapped.cfg.is_finite_horizon:
            extras["time_outs"] = truncated

        return obs, rewards, dones, extras

    def _find_nonfinite_envs(
        self, obs: TensorDict, rewards: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:

        invalid_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=rewards.device)
        invalid_sources = {}

        for key, value in obs.items(include_nested=True, leaves_only=True):
            if not (value.is_floating_point() or value.is_complex()):
                continue
            source_mask = ~torch.isfinite(value).reshape(self.num_envs, -1).all(dim=1)
            source_name = "/".join(key) if isinstance(key, tuple) else key
            invalid_sources[f"obs/{source_name}"] = source_mask
            invalid_mask |= source_mask

        reward_mask = ~torch.isfinite(rewards).reshape(self.num_envs, -1).all(dim=1)
        invalid_sources["rewards"] = reward_mask
        invalid_mask |= reward_mask
        return invalid_mask, invalid_sources

    def _request_hard_reset(self, env_ids: torch.Tensor) -> None:

        sim = getattr(self.unwrapped, "sim", None)
        physics_manager = getattr(sim, "physics_manager", None)
        request_hard_reset = getattr(physics_manager, "request_hard_reset", None)
        if request_hard_reset is not None:
            request_hard_reset(env_ids)

    def close(self) -> None:

        return self.env.close()

    def _modify_action_space(self) -> None:

        if self.clip_actions is None:
            return

        import gymnasium as gym

        self.unwrapped.single_action_space = gym.spaces.Box(
            low=-self.clip_actions,
            high=self.clip_actions,
            shape=(self.num_actions,),
        )
        self.unwrapped.action_space = gym.vector.utils.batch_space(
            self.unwrapped.single_action_space,
            self.num_envs,
        )
