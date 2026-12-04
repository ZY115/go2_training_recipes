from __future__ import annotations

import argparse
import random
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rsl_rl.base.base_runner_config import RslRlBaseRunnerCfg


def add_rsl_rl_args(parser: argparse.ArgumentParser) -> None:


    arg_group = parser.add_argument_group("rsl_rl", description="Arguments for RSL-RL agent.")

    arg_group.add_argument(
        "--experiment_name", type=str, default=None, help="Name of the experiment folder where logs will be stored."
    )
    arg_group.add_argument("--run_name", type=str, default=None, help="Run name suffix to the log directory.")

    arg_group.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Resume policy training from a checkpoint.",
    )
    arg_group.add_argument("--load_run", type=str, default=None, help="Name of the run folder to resume from.")
    arg_group.add_argument("--checkpoint", type=str, default=None, help="Checkpoint file to load.")

    arg_group.add_argument(
        "--logger",
        type=str,
        default=None,
        choices={"wandb", "tensorboard", "swanlab"},
        help="Logger module to use.",
    )
    arg_group.add_argument(
        "--log_project_name",
        type=str,
        default=None,
        help="Name of the logging project when using wandb or swanlab.",
    )
    arg_group.add_argument("--robogauge", action="store_true", help="Enable asynchronous RoboGauge evaluation.")
    arg_group.add_argument(
        "--robogauge_port", type=int, default=None, help="RoboGauge server port (overrides the runner config)."
    )
    parser.add_argument("--log_interval", type=int, default=None, help="Number of iterations between logging.")


def parse_rsl_rl_cfg(task_name: str, args_cli: argparse.Namespace) -> RslRlBaseRunnerCfg:


    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry


    rslrl_cfg: RslRlBaseRunnerCfg = load_cfg_from_registry(task_name, "rsl_rl_cfg_entry_point")
    if rslrl_cfg.experiment_name == "":
        rslrl_cfg.experiment_name = task_name.lower().replace("-", "_").removesuffix("_play")
    rslrl_cfg = update_rsl_rl_cfg(rslrl_cfg, args_cli)
    return rslrl_cfg


def update_rsl_rl_cfg(agent_cfg: RslRlBaseRunnerCfg, args_cli: argparse.Namespace) -> RslRlBaseRunnerCfg:


    if hasattr(args_cli, "seed") and args_cli.seed is not None:

        if args_cli.seed == -1:
            args_cli.seed = random.randint(0, 10000)
        agent_cfg.seed = args_cli.seed
    if args_cli.resume is not None:
        agent_cfg.resume = args_cli.resume
    if args_cli.load_run is not None:
        agent_cfg.load_run = args_cli.load_run
    if args_cli.checkpoint is not None:
        agent_cfg.load_checkpoint = args_cli.checkpoint
    if args_cli.experiment_name is not None:
        agent_cfg.experiment_name = args_cli.experiment_name
    if args_cli.run_name is not None:
        agent_cfg.run_name = args_cli.run_name
    if args_cli.logger is not None:
        agent_cfg.logger = args_cli.logger

    if agent_cfg.logger in {"wandb", "swanlab"} and args_cli.log_project_name:
        agent_cfg.wandb_project = args_cli.log_project_name
        agent_cfg.swanlab_project = args_cli.log_project_name
    if args_cli.log_interval is not None:
        agent_cfg.log_interval = args_cli.log_interval

    robogauge_cfg = getattr(agent_cfg, "robogauge", None)
    robogauge_override_requested = args_cli.robogauge or args_cli.robogauge_port is not None
    if robogauge_override_requested and robogauge_cfg is None:
        raise ValueError(f"Runner {agent_cfg.class_name!r} does not support RoboGauge evaluation.")
    if robogauge_cfg is not None:
        if args_cli.robogauge:
            robogauge_cfg.enabled = True
        if args_cli.robogauge_port is not None:
            robogauge_cfg.port = args_cli.robogauge_port

    if agent_cfg.experiment_name == "":
        task_name = args_cli.task
        agent_cfg.experiment_name = task_name.lower().replace("-", "_").removesuffix("_play")

    return agent_cfg
