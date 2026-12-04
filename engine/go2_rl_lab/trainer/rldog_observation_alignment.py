import torch


def latest_frame(history):
    if history.shape[-1]!=450:
        raise ValueError('Expected450D term-major10-frame history')
    widths=(3,3,3,12,12,12)
    return torch.cat([part.reshape(*part.shape[:-1],10,width)[...,-1,:]
                      for part,width in zip(torch.split(history,[10*w for w in widths],dim=-1),widths)],dim=-1)


def aligned_observations(obs):
    result=obs.clone(recurse=False)
    result['single_obs']=latest_frame(obs['policy'])
    return result
