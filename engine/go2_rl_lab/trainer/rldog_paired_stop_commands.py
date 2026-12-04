import os
import torch
from rldog_phase_commands import PhaseJitterFlightCommand
from rldog_paired_stop_math import transition
from go2_rl_lab.tasks.stairs.env_cfg import flight_mask
from go2_rl_lab.utils.terrains import get_assigned_terrain_masks


class PairedStopFlightCommand(PhaseJitterFlightCommand):
    def __init__(self,*args,**kwargs):
        self.paired_enabled=int(os.environ['RLDOG_PAIRED_STOPS'])
        assert self.paired_enabled in (0,1)
        self.paired_stage=None
        super().__init__(*args,**kwargs)
        self._ensure_paired()
        print(f'[PAIRED_STOP_INIT] enabled={self.paired_enabled} command_history_only=True',flush=True)

    def _ensure_paired(self):
        if self.paired_stage is not None:return
        self.paired_stage=torch.zeros(self.num_envs,device=self.device,dtype=torch.long)
        self.paired_reset=torch.zeros(self.num_envs,device=self.device,dtype=torch.bool)
        self.paired_was_moving=torch.zeros_like(self.paired_reset)
        self.paired_counts=torch.zeros_like(self.paired_stage)
        self.paired_ticks=0;self.paired_forced=0;self.paired_ascent_first=0;self.paired_ascent_repeat=0
        self.paired_force_logged=False;self.paired_repeat_logged=False

    def _ids(self,ids):
        if ids is None:return torch.arange(self.num_envs,device=self.device)
        if isinstance(ids,slice):return torch.arange(self.num_envs,device=self.device)[ids]
        return torch.as_tensor(ids,device=self.device,dtype=torch.long)

    def reset(self,env_ids=None):
        self._ensure_paired();ids=self._ids(env_ids)
        self.paired_reset[ids]=True;self.paired_stage[ids]=0;self.paired_counts[ids]=0;self.paired_was_moving[ids]=False
        try:return super().reset(env_ids)
        finally:
            self.paired_reset[ids]=False
            assert not self.paired_stage[ids].any()

    def _resample(self,env_ids):
        self._ensure_paired();ids=self._ids(env_ids)
        was=self._flight_stop_active[ids].clone() if hasattr(self,'_flight_stop_active') else torch.zeros(len(ids),dtype=torch.bool,device=self.device)
        super()._resample(env_ids)
        if not len(ids):return
        natural=self._flight_stop_active[ids].clone();flight=flight_mask(self._env)[ids]
        force,stopped,next_stage=transition(self.paired_stage[ids],natural,was,self.paired_reset[ids],flight,self.paired_enabled)

        lo,hi=self._env.cfg.flight_stop_duration_range
        duration=lo+(hi-lo)*torch.rand(len(ids),device=self.device)
        newly_forced=force & ~natural;selected=ids[newly_forced]
        before_cmd=self._requested_velocity_command_b[ids].clone();before_timer=self.time_left[ids].clone()
        self._flight_stop_active[ids]=stopped;self.paired_stage[ids]=next_stage
        self._requested_velocity_command_b[selected]=0.;self.time_left[selected]=duration[newly_forced]
        if len(selected):
            old_velocity=self.velocity_command_b[selected,:2].clone()
            self._apply_terrain_command_limits(selected)
            self.commands_xy_accumulation[selected]+=self.velocity_command_b[selected,:2]-old_velocity
        assert torch.equal(self._requested_velocity_command_b[ids[~newly_forced]],before_cmd[~newly_forced])
        assert torch.equal(self.time_left[ids[~newly_forced]],before_timer[~newly_forced])
        if len(selected):
            self.paired_forced+=len(selected)
            assert not self.paired_reset[selected].any() and flight[newly_forced].all()
            if not self.paired_force_logged:
                print(f'[PAIRED_STOP_FORCE] enabled={self.paired_enabled} new_second_stops={len(selected)} reset_excluded=True nonflight_unchanged=True timer_range={float(self.time_left[selected].min())},{float(self.time_left[selected].max())}',flush=True)
                self.paired_force_logged=True

    def _update_command(self):
        super()._update_command();self._ensure_paired()
        moving=self.velocity_command_b.abs().amax(dim=-1)>1e-6
        onset=self.paired_was_moving & ~moving & ~self.paired_reset & (self._env.episode_length_buf>1)
        self.paired_counts[onset]+=1
        ascent=get_assigned_terrain_masks(self._env)['stair_flight_up']
        first=onset & ascent & (self.paired_counts==1);repeat=onset & ascent & (self.paired_counts>=2)
        self.paired_ascent_first+=int(first.sum());self.paired_ascent_repeat+=int(repeat.sum())
        if repeat.any() and not self.paired_repeat_logged:
            print(f'[PAIRED_STOP_ONSET] enabled={self.paired_enabled} ascending_second={int(repeat.sum())} actual_zero_command=True',flush=True)
            self.paired_repeat_logged=True
        self.paired_was_moving.copy_(moving);self.paired_ticks+=1
        if self.phase_radius == .4:

            mask=onset & ascent
            if mask.any():
                robot=self._env.scene['robot']
                params=self._env.reward_manager.get_term_cfg('track_lin_vel_xy_exp').params
                sensor=self._env.scene.sensors[params['sensor_cfg'].name]
                loads=torch.linalg.vector_norm(sensor.data.net_forces_w.torch[:,params['sensor_cfg'].body_ids],dim=-1)[mask]
                assert loads.shape[1]==4
                bits=((loads>10).long()*torch.tensor([1,2,4,8],device=self.device)).sum(-1)
                hist=torch.bincount(bits,minlength=16)
                velocity=robot.data.root_lin_vel_w.torch[mask]
                assert torch.isfinite(velocity).all() and torch.isfinite(loads).all()
                if not hasattr(self,'_wide_support_hist'):
                    self._wide_support_hist=torch.zeros(16,device=self.device,dtype=torch.long)
                    self._wide_velocity_sum=torch.zeros(3,device=self.device)
                    self._wide_velocity_abs_sum=torch.zeros(3,device=self.device)
                self._wide_support_hist+=hist
                self._wide_velocity_sum+=velocity.sum(0)
                self._wide_velocity_abs_sum+=velocity.abs().sum(0)
            if self.paired_ticks%100==0 and hasattr(self,'_wide_support_hist'):
                n=int(self._wide_support_hist.sum())
                print(f'[WIDE_PHASE_ENTRY] radius=0.4 ticks={self.paired_ticks} ascent_onsets={n} '
                      f'support_bitmask_hist={self._wide_support_hist.tolist()} '
                      f'velocity_mean={(self._wide_velocity_sum/n).tolist()} '
                      f'velocity_abs_mean={(self._wide_velocity_abs_sum/n).tolist()} read_only=True',flush=True)
        if self.paired_ticks%100==0:
            print(f'[PAIRED_STOP_COVERAGE] enabled={self.paired_enabled} ticks={self.paired_ticks} ascent_first={self.paired_ascent_first} ascent_repeat={self.paired_ascent_repeat} forced={self.paired_forced}',flush=True)
