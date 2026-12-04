from dataclasses import MISSING
from typing import Literal

from isaaclab.utils.configclass import configclass


@configclass
class RslRlBaseRunnerCfg:


    class_name: str = MISSING


    seed: int = 42


    device: str = "cuda:0"


    num_steps_per_env: int = MISSING


    max_iterations: int = MISSING


    obs_groups: dict[str, list[str]] = MISSING


    clip_actions: float | None = None


    clip_rewards: float | None = None


    save_interval: int = MISSING


    log_interval: int = 10


    experiment_name: str = MISSING


    run_name: str = ""


    logger: Literal["tensorboard", "swanlab", "wandb"] = "tensorboard"


    wandb_project: str = "go2-rl-lab"


    swanlab_project: str = "go2-rl-lab"


    resume: bool = False


    load_run: str = ".*"


    load_checkpoint: str = "model_.*.pt"
