import os
import torch
from go2_rl_lab.tasks.stairs.env_cfg import FlightCommand, flight_mask
from rldog_phase_jitter_math import jitter_moving_timers


class PhaseJitterFlightCommand(FlightCommand):
    def __init__(self,*args,**kwargs):
        self.phase_radius=float(os.environ['RLDOG_STOP_PHASE_RADIUS'])
        self._phase_timer_logged=False
        self._phase_transition_logged=False
        self._phase_was_moving=None
        super().__init__(*args,**kwargs)

    def _resample(self,env_ids):
        super()._resample(env_ids)
        if isinstance(env_ids,slice):env_ids=torch.arange(self.num_envs,device=self.device)[env_ids]
        ids=torch.as_tensor(env_ids,device=self.device,dtype=torch.long)
        if not len(ids):return
        flight=flight_mask(self._env)[ids]
        stopped=self._flight_stop_active[ids] if hasattr(self,'_flight_stop_active') else torch.zeros_like(flight)
        old=self.time_left[ids].clone()
        changed,offset,eligible=jitter_moving_timers(old,flight,stopped,self.phase_radius,self._env.step_dt)
        self.time_left[ids]=changed
        if eligible.any() and not self._phase_timer_logged:
            assert torch.equal(changed[~eligible],old[~eligible])
            print(f'[STOP_PHASE_JITTER] radius={self.phase_radius} moving={int(eligible.sum())} '
                  f'offset_min={float(offset[eligible].min())} offset_max={float(offset[eligible].max())} '
                  f'stopped_and_nonflight_unchanged=True draw_count={len(ids)}',flush=True)
            self._phase_timer_logged=True

    def _update_command(self):
        super()._update_command()
        moving=self.velocity_command_b.abs().amax(dim=-1)>1.e-6
        if self._phase_was_moving is None:self._phase_was_moving=torch.zeros_like(moving)
        transition=(self._phase_was_moving & ~moving & flight_mask(self._env) & (self._env.episode_length_buf>1))
        if transition.any() and not self._phase_transition_logged:
            print(f'[STOP_PHASE_TRANSITION] radius={self.phase_radius} nonreset_moving_to_stop={int(transition.sum())}',flush=True)
            self._phase_transition_logged=True
        self._phase_was_moving.copy_(moving)
