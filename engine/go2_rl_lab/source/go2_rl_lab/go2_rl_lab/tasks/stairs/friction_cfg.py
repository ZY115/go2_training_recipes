import torch
import warp as wp
from newton import ModelFlags
from isaaclab.managers import EventTermCfg
from isaaclab.utils.configclass import configclass
from go2_rl_lab.tasks.stairs.focused_cfg import FocusedStairsCfg


def sample_effective_friction(env, env_ids, bands):


    manager = env.sim.physics_manager
    if not hasattr(manager, 'get_model'):
        raise RuntimeError('go2-stairs-friction requires Newton MuJoCo-Warp')
    ids = torch.arange(env.num_envs, device=env.device)
    if env_ids is not None:
        ids = ids[env_ids] if isinstance(env_ids, slice) else torch.as_tensor(env_ids,device=env.device,dtype=torch.long)
    bounds = torch.tensor(bands,device=env.device,dtype=torch.float32)
    if bounds.ndim != 2 or bounds.shape[1] != 2 or torch.any(bounds[:,0] <= 0) or torch.any(bounds[:,1] < bounds[:,0]):
        raise ValueError('Friction bands must have positive ordered bounds')
    selected = torch.randint(len(bands),(len(ids),),device=env.device)
    lo,hi = bounds[selected,0],bounds[selected,1]
    mu = lo+(hi-lo)*torch.rand(len(ids),device=env.device)
    asset = env.scene['robot']
    model = manager.get_model()
    friction = wp.to_torch(asset._root_view.get_attribute('shape_material_mu',model)[:,0])
    restitution = wp.to_torch(asset._root_view.get_attribute('shape_material_restitution',model)[:,0])
    friction[ids,:] = mu[:,None]
    restitution[ids,:] = 0.
    if not hasattr(env,'sampled_surface_mu'):
        env.sampled_surface_mu = torch.full((env.num_envs,),float('nan'),device=env.device)
    env.sampled_surface_mu[ids] = mu
    manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)


@configclass
class FrictionStairsCfg(FocusedStairsCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.terrain.physics_material.static_friction = 0.
        self.scene.terrain.physics_material.dynamic_friction = 0.
        self.scene.terrain.physics_material.restitution = 0.
        self.sim.physics_material = self.scene.terrain.physics_material
        self.events.randomize_rigid_body_material = EventTermCfg(
            func=sample_effective_friction,mode='reset',
            params={'bands': ((.2,.35),(.35,.5),(.5,.8),(.8,1.2))})
