import argparse
import signal
import sys

from isaaclab.app import add_launcher_args, launch_simulation


import cli_args
import port_args
import runtime_args


parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, required=True, help="Task ID to train.")
parser.add_argument(
    "--physics",
    type=str,
    choices=("isaacsim_physx", "newton_mjwarp"),
    default=None,
    help="Physics preset. Defaults to Newton MuJoCo-Warp.",
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument(
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)

cli_args.add_rsl_rl_args(parser)

port_args.add_rerun_port_args(parser)

add_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
port_args.validate_rerun_port_args(parser, args_cli)


if args_cli.physics is not None:
    if any(arg.lstrip("-").startswith("physics=") for arg in hydra_args):
        parser.error("Use either '--physics NAME' or 'physics=NAME', not both.")
    hydra_args.append(f"physics={args_cli.physics}")


if args_cli.video and "kit" in (args_cli.visualizer or []):
    args_cli.enable_cameras = True


sys.argv = [sys.argv[0], *hydra_args]

runtime_args.bootstrap_runtime(args_cli, hydra_args)

import inspect
import os
import shutil
import torch
from datetime import datetime

import video_utils

if args_cli.video:
    video_utils.configure_video_writer()

import go2_rl_lab.tasks
import gymnasium as gym
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab_newton.physics import NewtonCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.io import dump_yaml
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils import resolve_task_config
from isaaclab_rl.entrypoints.common import apply_video_recording

from rsl_rl.base.base_runner import BaseRunner
from rsl_rl.base.base_runner_config import RslRlBaseRunnerCfg
from rsl_rl.base.env import RslRlVecEnvWrapper
from rsl_rl.utils import resolve_callable

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def _exit_on_sigint(signum: int, _frame: object) -> None:

    print(f"[INFO] Received signal {signum}; terminating worker immediately.", file=sys.stderr, flush=True)
    os._exit(128 + signum)


def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlBaseRunnerCfg) -> None:


    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )


    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device


    visualizer_enabled = any(name != "none" for name in (args_cli.visualizer or []))
    env_cfg.scene.robot.spawn.visuals_enabled = bool(args_cli.video or visualizer_enabled)
    if isinstance(env_cfg.sim.physics, NewtonCfg):
        env_cfg.sim.physics.load_visual_shapes = env_cfg.scene.robot.spawn.visuals_enabled
    port_args.apply_rerun_port_args(env_cfg, args_cli)


    if args_cli.distributed:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        visible_gpus = torch.cuda.device_count()
        env_cfg.sim.device = f"cuda:{local_rank}" if local_rank < visible_gpus else "cuda:0"
        agent_cfg.device = env_cfg.sim.device


        seed = agent_cfg.seed + local_rank
        env_cfg.seed = seed
        agent_cfg.seed = seed


        signal.signal(signal.SIGINT, _exit_on_sigint)


    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")

    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    print(f"Exact experiment name requested from command line: {log_dir}")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)


    video_utils.configure_video_capture(env_cfg, args_cli)
    apply_video_recording(env_cfg, log_dir, args_cli)
    launcher_args = vars(args_cli).copy()
    launcher_args["physics"] = None

    with launch_simulation(env_cfg, launcher_args):
        agent_cfg.device = env_cfg.sim.device
        train(env_cfg, agent_cfg, log_dir)


def train(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlBaseRunnerCfg, log_dir: str) -> None:

    log_root_path = os.path.dirname(log_dir)
    from rldog_paired_stop_commands import PairedStopFlightCommand
    from rldog_train_radar_margin import install as install_margin
    from rldog_early_contact import install as install_contact
    env_cfg.commands.base_velocity.class_type = PairedStopFlightCommand
    env = gym.make(args_cli.task, cfg=env_cfg)
    install_margin(env.unwrapped)
    install_contact(env.unwrapped)

    completed = False
    try:

        resume_path = None
        if agent_cfg.resume:
            if args_cli.checkpoint is not None:
                resume_path = retrieve_file_path(args_cli.checkpoint)
            else:
                resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)


        env = RslRlVecEnvWrapper(
            env,
            clip_actions=agent_cfg.clip_actions,
            clip_rewards=agent_cfg.clip_rewards,
        )

        agent_cfg_dict = agent_cfg.to_dict()


        runner_class = resolve_callable(agent_cfg.class_name)
        runner: BaseRunner = runner_class(env, agent_cfg_dict, log_dir=log_dir, device=agent_cfg.device)

        runner.add_git_repo_to_log(__file__)

        if resume_path is not None:
            print(f"[INFO]: Loading model checkpoint from: {resume_path}")

            runner.load(resume_path)

            completed_iterations = runner.current_learning_iteration + 1
            env.unwrapped.common_step_counter = completed_iterations * agent_cfg.num_steps_per_env
            print(
                "[INFO]: Restored environment curriculum progress: "
                f"iteration={completed_iterations}, common_step_counter={env.unwrapped.common_step_counter}"
            )


        dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
        dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg_dict)

        shutil.copy(
            inspect.getfile(env_cfg.__class__),
            os.path.join(log_dir, "params", os.path.basename(inspect.getfile(env_cfg.__class__))),
        )


        runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
        runner.export_policy_as_onnx(path=log_dir, filename="policy.onnx")
        completed = True

    finally:
        env.close()

        if completed and torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    try:
        main(*resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point", overrides=hydra_args))
    finally:
        runtime_args.shutdown_runtime()
