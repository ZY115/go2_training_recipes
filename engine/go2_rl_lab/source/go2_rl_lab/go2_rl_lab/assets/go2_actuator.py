from __future__ import annotations

import torch

from isaaclab.actuators import DelayedPDActuator, DelayedPDActuatorCfg
from isaaclab.actuators.actuator_base import resolve_joint_parameter
from isaaclab.utils.configclass import configclass
from isaaclab.utils.types import ArticulationActions


class Go2Actuator(DelayedPDActuator):


    cfg: Go2ActuatorCfg

    def __init__(self, cfg: Go2ActuatorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)

        self._effort_y1 = self._resolve_motor_parameter(cfg.Y1, 1e9)
        self._effort_y2 = self._resolve_motor_parameter(cfg.Y2, cfg.Y1)
        self._velocity_x1 = self._resolve_motor_parameter(cfg.X1, 1e9)
        self._velocity_x2 = self._resolve_motor_parameter(cfg.X2, 1e9)
        self._friction_static = self._resolve_motor_parameter(cfg.Fs, 0.0)
        self._friction_dynamic = self._resolve_motor_parameter(cfg.Fd, 0.0)
        self._activation_vel = self._resolve_motor_parameter(cfg.Va, 0.01)

    def _resolve_motor_parameter(self, value, default) -> torch.Tensor:

        return resolve_joint_parameter(value, default, self.joint_names, self._num_envs, self._device)

    def compute(
        self,
        control_action: ArticulationActions,
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
    ) -> ArticulationActions:

        control_action = super().compute(control_action, joint_pos, joint_vel)

        self.applied_effort -= (
            self._friction_static * torch.tanh(joint_vel / self._activation_vel)
            + self._friction_dynamic * joint_vel
        )

        control_action.joint_positions = None
        control_action.joint_velocities = None
        control_action.joint_efforts = self.applied_effort
        return control_action

    def _clip_effort(self, effort: torch.Tensor, joint_vel: torch.Tensor) -> torch.Tensor:

        same_direction = joint_vel * effort > 0
        max_effort = torch.where(same_direction, self._effort_y1, self._effort_y2)
        max_effort = torch.where(
            joint_vel.abs() < self._velocity_x1,
            max_effort,
            self._compute_effort_limit(max_effort, joint_vel),
        )
        return torch.clip(effort, -max_effort, max_effort)

    def _compute_effort_limit(self, max_effort: torch.Tensor, joint_vel: torch.Tensor) -> torch.Tensor:

        slope = -max_effort / (self._velocity_x2 - self._velocity_x1)
        limit = slope * (joint_vel.abs() - self._velocity_x1) + max_effort
        return limit.clip(min=0.0)


@configclass
class Go2ActuatorCfg(DelayedPDActuatorCfg):


    class_type: type = Go2Actuator

    joint_effort_limit: float = 1.0e9


    X1: float = 13.5


    X2: float = 30.0


    Y1: float = 20.2


    Y2: float = 23.4


    Fs: float = 0.0


    Fd: float = 0.0


    Va: float = 0.01
