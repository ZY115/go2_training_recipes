from dataclasses import MISSING
from typing import Literal

from isaaclab.utils.configclass import configclass

from rsl_rl.base.base_runner_config import RslRlBaseRunnerCfg
from rsl_rl.utils.robogauge_evaluator import RoboGaugeEvaluatorCfg


@configclass
class SymmetryCfg:


    use_symmetric_augmentation: bool = True


    symmetry_class: str = "go2_rl_lab.utils.symmetry:Go2Symmetry"


@configclass
class RslRlPpoActorCriticCfg:


    class_name: str = "rsl_rl.ppo:ActorCritic"


    init_noise_std: float = MISSING


    noise_std_type: Literal["scalar", "log"] = "scalar"


    state_dependent_std: bool = False


    actor_obs_normalization: bool = False


    critic_obs_normalization: bool = False


    actor_hidden_dims: list[int] = MISSING


    critic_hidden_dims: list[int] = MISSING


    activation: str = MISSING


@configclass
class RslRlPpoAlgorithmCfg:


    class_name: str = "rsl_rl.ppo:PPO"


    num_learning_epochs: int = MISSING


    num_mini_batches: int = MISSING


    learning_rate: float = MISSING


    schedule: str = MISSING


    gamma: float = MISSING


    lam: float = MISSING


    entropy_coef: float = MISSING


    desired_kl: float = MISSING


    max_grad_norm: float = MISSING


    value_loss_coef: float = MISSING


    use_clipped_value_loss: bool = MISSING


    clip_param: float = MISSING


    normalize_advantage_per_mini_batch: bool = False


    symmetry_cfg: SymmetryCfg = SymmetryCfg()


@configclass
class RslRlPpoRunnerCfg(RslRlBaseRunnerCfg):


    class_name: str = "rsl_rl.ppo:PPORunner"


    policy: RslRlPpoActorCriticCfg = MISSING


    algorithm: RslRlPpoAlgorithmCfg = MISSING


    robogauge: RoboGaugeEvaluatorCfg = RoboGaugeEvaluatorCfg()


__all__ = [
    "RslRlPpoActorCriticCfg",
    "RslRlPpoAlgorithmCfg",
    "RslRlPpoRunnerCfg",
    "SymmetryCfg",
]
