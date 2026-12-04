import torch


def sample_flight_stops(command, reset_ids, flight_ids, probability, duration_range):

    if not 0. <= probability <= 1.:
        raise ValueError('Stop probability must be within [0, 1]')
    if probability == 0.:
        return
    lo, hi = duration_range
    if not 0. < lo <= hi:
        raise ValueError('Stop duration must be positive and ordered')
    if not hasattr(command, '_flight_stop_active'):
        command._flight_stop_active = torch.zeros(command.num_envs, dtype=torch.bool, device=command.device)
    was_stopped = command._flight_stop_active[flight_ids].clone()
    command._flight_stop_active[reset_ids] = False
    selected = (torch.rand(len(flight_ids), device=command.device) < probability) & ~was_stopped
    stopped = flight_ids[selected]
    command._flight_stop_active[stopped] = True
    command._requested_velocity_command_b[stopped] = 0.
    command.time_left[stopped] = lo + (hi-lo)*torch.rand(len(stopped), device=command.device)


def apply_flight_stops(command, flight_mask):

    if not hasattr(command, '_flight_stop_active'):
        return
    active = command._flight_stop_active & flight_mask
    command.velocity_command_b[active] = 0.
    command.metrics['flight_stop_active'] = active.float()
    command.metrics['flight_stop_command_error'] = torch.where(
        active, command.velocity_command_b.abs().amax(dim=-1), 0.)
    if not getattr(command, '_flight_stop_reported', False) and bool(active.any()):
        command._flight_stop_reported = True
        print(f'[FLIGHT_STOP_SMOKE] active={int(active.sum())} max_abs_command={float(command.velocity_command_b[active].abs().max())}', flush=True)
