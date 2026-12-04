import torch


def jitter_moving_timers(timers, flight, stopped, radius, dt=.02):
    if radius not in (0., .08, .4) or abs(dt-.02)>1.e-8:
        raise ValueError('Supported jitter radii: zero,80ms,400ms at50Hz')
    if radius == .4:
        draws=torch.randint(0,41,timers.shape,device=timers.device)
        offsets=(draws-20).to(timers.dtype)*dt
    else:

        draws=torch.randint(0,9,timers.shape,device=timers.device)
        offsets=(draws-4).to(timers.dtype)*dt*(radius/.08)
    eligible=flight & ~stopped
    applied=torch.where(eligible,offsets,torch.zeros_like(offsets))
    result=timers+applied
    assert torch.equal(result[~eligible],timers[~eligible])
    return result,applied,eligible
