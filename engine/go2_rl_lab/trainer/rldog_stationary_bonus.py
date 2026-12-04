import torch


def bonus(world_velocity, commands, coefficient):
    assert coefficient in (0.,.25)
    stopped=(commands.abs()<=1.e-6).all(dim=-1)
    stationary=torch.exp(-world_velocity[:,:2].square().sum(-1)/(.05**2))
    return torch.where(stopped,coefficient*stationary,torch.zeros_like(stationary)),stopped


def _reward(env,std,command_name,asset_cfg,sensor_cfg,coefficient,**kwargs):
    from go2_rl_lab.tasks.stairs.clearance import support_speed_tracking
    assert std==.5 and env.reward_manager.get_term_cfg('track_lin_vel_xy_exp').weight==2.
    original=support_speed_tracking(env,std,command_name,asset_cfg,sensor_cfg,**kwargs)
    command=env.command_manager.get_command(command_name)
    velocity=env.scene[asset_cfg.name].data.root_lin_vel_w.torch
    extra,stopped=bonus(velocity,command,coefficient)
    result=original if coefficient==0. else original+extra
    assert torch.equal(result[~stopped],original[~stopped])
    if not getattr(env,'_rldog_stationary_bonus_logged',False) and stopped.any():
        assert torch.isfinite(result).all()
        if coefficient==0.:assert torch.equal(result,original)
        print(f'[STATIONARY_BONUS] coefficient={coefficient} speed_scale=0.05 stopped={int(stopped.sum())} '
              f'extra_min={float(extra[stopped].min())} extra_max={float(extra[stopped].max())} '
              f'moving_exact=True original_braking_retained=True world_xy=True',flush=True)
        env._rldog_stationary_bonus_logged=True
    return result


def stop_stationary_tracking(env,std,command_name,asset_cfg,sensor_cfg):
    return _reward(env,std,command_name,asset_cfg,sensor_cfg,.25)


def control_stationary_tracking(env,std,command_name,asset_cfg,sensor_cfg):
    return _reward(env,std,command_name,asset_cfg,sensor_cfg,0.)


def self_test():
    v=torch.tensor([[0.,0.,0.],[.05,0.,0.],[.1,0.,0.],[.5,0.,0.],[0.,0.,2.]])
    cmd=torch.zeros_like(v);b,_=bonus(v,cmd,.25)
    assert b[0]==.25 and b[4]==.25 and b[0]>b[1]>b[2]>b[3]
    assert torch.allclose(b[1],torch.tensor(.25/2.718281828))
    rot=v.clone();rot[:,0]=-v[:,1];rot[:,1]=v[:,0];assert torch.equal(b,bonus(rot,cmd,.25)[0])
    for c in ([.1,0.,0.],[0.,.1,0.],[0.,0.,.1]):
        cmd[:]=torch.tensor(c);assert not bonus(v,cmd,.25)[0].any()
    assert not bonus(v,torch.zeros_like(v),0.)[0].any()

    cmd.zero_();old=torch.exp(-v[:,:2].square().sum(-1)/.5**2)
    assert torch.all(old+bonus(v,cmd,.25)[0]>=old)
    print('stationary bonus: zero-command-only, yaw/moving exclusion, world yaw invariance, vertical exclusion, bounds and disabled control passed')

if __name__=='__main__':self_test()
