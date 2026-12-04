import math
import torch


def lateral_cost(error, active, coefficient=.25):
    assert coefficient == .25
    cost = coefficient * torch.clamp(error.abs() / .05, min=0., max=3.).square()
    return torch.where(active, cost, torch.zeros_like(cost))


class LateralState:

    def __init__(self):
        self.step = None
        self.filtered = None

    def compute(self, error, active, step, dt):
        if self.filtered is None:
            self.filtered = torch.zeros_like(error)
        if self.step != step:
            alpha = 1. - math.exp(-dt / .5)
            self.filtered = torch.where(active, self.filtered + alpha * (error - self.filtered), torch.zeros_like(error))
            self.step = step
        else:
            self.filtered = torch.where(active, self.filtered, torch.zeros_like(error))
        return lateral_cost(self.filtered, active)


def post_contact_lateral_tracking(env, std, command_name, asset_cfg, sensor_cfg):
    from rldog_stationary_bonus import stop_stationary_tracking
    original = stop_stationary_tracking(env, std, command_name, asset_cfg, sensor_cfg)
    assert std == .5 and env.reward_manager.get_term_cfg('track_lin_vel_xy_exp').weight == 2.
    velocity = env.scene[asset_cfg.name].data.root_lin_vel_b.torch
    commands = env.command_manager.get_command(command_name)
    contact = env._early_contact_probe.latched
    valid = env.episode_length_buf > 1
    if not hasattr(env, '_rldog_lateral_state'):
        env._rldog_lateral_state = LateralState()
    state = env._rldog_lateral_state
    cost = state.compute(velocity[:, 1] - commands[:, 1], contact & valid,
                         int(env.common_step_counter), env.step_dt)
    result = original - cost
    assert torch.isfinite(result).all()
    assert torch.equal(result[~(contact & valid)], original[~(contact & valid)])
    if cost.any() and not getattr(env, '_rldog_lateral_cost_logged', False):
        print(f'[LATERAL_TRACKING] coefficient=0.25 scale=0.05 weight=2.0 contact_latched=True before_contact_exact=True actor_inputs_added=0 '
              f'active={int((cost>0).sum())} max_cost={float(cost.max())} body_frame_command_error=True filter_tau=0.5 once_per_step=True', flush=True)
        env._rldog_lateral_cost_logged = True
    return result
