import gymnasium as gym

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab_tasks.utils import resolve_task_config


def parse_env_cfg(
    task_name: str,
    device: str | None = None,
    num_envs: int | None = None,
    use_fabric: bool | None = None,
    entry_point_key: str = "env_cfg_entry_point",
    physics: str | None = None,
) -> ManagerBasedRLEnvCfg:


    spec = gym.spec(task_name.split(":")[-1])
    original_entry = spec.kwargs["env_cfg_entry_point"]
    spec.kwargs["env_cfg_entry_point"] = spec.kwargs[entry_point_key]
    try:
        overrides = [f"physics={physics}"] if physics is not None else []
        cfg, _ = resolve_task_config(task_name, None, overrides=overrides)
    finally:
        spec.kwargs["env_cfg_entry_point"] = original_entry

    if isinstance(cfg, dict):
        raise RuntimeError(f"Configuration for task {task_name!r} must be a configuration class.")


    if device is not None:
        cfg.sim.device = device

    if use_fabric is not None:
        cfg.sim.use_fabric = use_fabric

    if num_envs is not None:
        cfg.scene.num_envs = num_envs

    return cfg
