import torch


def support_gate(z, force):
    loaded=torch.linalg.vector_norm(force,dim=-1)>10.
    assert z.shape[1]==4
    front=torch.where(loaded[:,:2],z[:,:2],-torch.inf).amax(1)
    rear=torch.where(loaded[:,2:],z[:,2:],torch.inf).amin(1)
    return loaded[:,:2].any(1)&loaded[:,2:].any(1)&(front-rear>.08)


def closing_penalty(gap,rate,latched,margin=.05):

    value=torch.clamp((.01-gap-.2*rate)/margin,min=0.,max=3.).square()
    return torch.where(latched & (rate<0),value,torch.zeros_like(value))


class ClosingState:
    def __init__(self):
        self.step=None
        self.previous_gap=None

    def compute(self,gap,raw_support,episode_length,step,dt,margin=.05):
        valid=episode_length>1
        if self.previous_gap is None:
            self.previous_gap=gap.clone()
            self.previous_valid=torch.zeros_like(valid)
            self.latched=torch.zeros_like(valid)
            self.extra=torch.zeros_like(gap)
        if self.step==step:
            self.latched &= valid
            self.previous_valid &= valid
            self.extra=torch.where(valid,self.extra,torch.zeros_like(self.extra))
            return self.extra
        self.latched=(self.latched & valid)|(raw_support & valid)
        rate=torch.where(valid & self.previous_valid,(gap-self.previous_gap)/dt,torch.zeros_like(gap))
        self.extra=closing_penalty(gap,rate,self.latched,margin)
        self.previous_gap=gap.clone()
        self.previous_valid=valid.clone()
        self.step=step
        return self.extra


def stop_mask(extra,commands):
    stopped=(commands.abs()<=1.e-6).all(dim=-1)
    return torch.where(stopped,extra,torch.zeros_like(extra)),stopped


def _radar_reward(env,margin=.05,stop_only=False,early_contact=False):
    from go2_rl_lab.tasks.stairs.clearance import surface_clearance
    gap=surface_clearance(env)
    original=torch.clamp((margin-gap)/margin,min=0.,max=3.).square()


    params=env.reward_manager.get_term_cfg('track_lin_vel_xy_exp').params
    robot=env.scene[params['asset_cfg'].name]
    z=robot.data.body_pos_w.torch[:,params['asset_cfg'].body_ids,2]
    force=env.scene.sensors[params['sensor_cfg'].name].data.net_forces_w.torch[:,params['sensor_cfg'].body_ids]
    raw=support_gate(z,force)
    if early_contact:
        probe=env._early_contact_probe
        valid=env.episode_length_buf>1
        probe.legacy.logical_and_(valid)
        probe.legacy.logical_or_(raw & valid)
        raw=raw | probe.latched
    if not hasattr(env,'_rldog_closing_state'):
        env._rldog_closing_state=ClosingState()
    state=env._rldog_closing_state
    extra=state.compute(gap,raw,env.episode_length_buf,int(env.common_step_counter),env.step_dt,margin)
    assert torch.isfinite(extra).all()
    assert not extra[~state.latched].any()
    if early_contact:
        earlier=(extra>0)&probe.latched&~probe.legacy
        if earlier.any() and not getattr(env,'_rldog_early_reward_logged',False):
            print(f'[EARLY_CONTACT_REWARD] positive_extra_before_legacy_support={int(earlier.sum())} actual_force_latched=True original_support_retained=True actor_inputs_added=0',flush=True)
            env._rldog_early_reward_logged=True
    if stop_only:
        extra,stopped=stop_mask(extra,env.command_manager.get_command('base_velocity'))
        assert not extra[~stopped].any()
        if extra.any() and not getattr(env,'_rldog_stop_closing_logged',False):
            print('[STOP_CLOSING] zero_command_only=True moving_extra_zero=True history_updates_while_moving=True',flush=True)
            env._rldog_stop_closing_logged=True
    if extra.any() and not getattr(env,'_rldog_closing_logged',False):
        print(f'[RADAR_CLOSING] horizon=0.2 reserve=0.01 scale={margin} latched_support_only={not early_contact} '
              f'active={int((extra>0).sum())} before_latch_zero=True actor_inputs_unchanged=True',flush=True)
        env._rldog_closing_logged=True
    return original+extra


def radar_closing_penalty(env,margin=.05):
    return _radar_reward(env,margin,False)


def radar_stop_closing_penalty(env,margin=.05):
    return _radar_reward(env,margin,True)


def radar_early_contact_penalty(env,margin=.05):
    return _radar_reward(env,margin,False,True)
