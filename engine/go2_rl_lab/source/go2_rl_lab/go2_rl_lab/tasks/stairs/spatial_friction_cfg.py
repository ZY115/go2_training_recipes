from dataclasses import replace

import torch
import warp as wp
from isaaclab.managers import EventTermCfg
from isaaclab.utils.configclass import configclass
from isaaclab_tasks.utils import PresetCfg
from go2_rl_lab.physics.spatial_mjwarp_manager import NewtonSpatialMJWarpManager
from go2_rl_lab.tasks.mixed.env_cfg import PhysicsCfg as MixedPhysicsCfg
from go2_rl_lab.tasks.stairs.friction_cfg import FrictionStairsCfg, sample_effective_friction
from go2_rl_lab.tasks.stairs.env_cfg import flight_mask


_BASE_PHYSICS = MixedPhysicsCfg().newton_mjwarp


@configclass
class SpatialPhysicsCfg(PresetCfg):

    newton_mjwarp = replace(
        _BASE_PHYSICS,
        class_type=None,
        solver_cfg=replace(_BASE_PHYSICS.solver_cfg,
                           class_type=NewtonSpatialMJWarpManager),
    )
    default = newton_mjwarp


def sample_spatial_friction(env, env_ids, bands):


    sample_effective_friction(env, env_ids, bands)
    manager = env.sim.physics_manager
    if not hasattr(manager, 'spatial_enabled'):
        raise RuntimeError('Spatial friction requires NewtonSpatialMJWarpManager')
    probability = env.cfg.spatial_friction_probability
    if not 0. <= probability <= 1.:
        raise ValueError('spatial_friction_probability must be between zero and one')
    ids = torch.arange(env.num_envs, device=env.device)
    if env_ids is not None:
        ids = ids[env_ids] if isinstance(env_ids, slice) else torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    selected = (torch.rand(len(ids), device=env.device) < probability) & flight_mask(env)[ids]
    reverse = torch.rand(len(ids), device=env.device) < .5
    low = .2 + .2 * torch.rand(len(ids), device=env.device)
    high = .8 + .4 * torch.rand(len(ids), device=env.device)
    uniform = env.sampled_surface_mu[ids]
    floor = torch.where(selected, torch.where(reverse, high, low), uniform)
    stair = torch.where(selected, torch.where(reverse, low, high), uniform)
    wp.to_torch(manager.spatial_enabled)[ids] = selected.to(torch.int32)
    wp.to_torch(manager.spatial_floor)[ids] = floor
    wp.to_torch(manager.spatial_stair)[ids] = stair

    wp.to_torch(manager.spatial_split)[ids] = env.scene.env_origins[ids, 0] + .75


@configclass
class SpatialFrictionStairsCfg(FrictionStairsCfg):
    spatial_friction_probability: float = .5

    def __post_init__(self):
        super().__post_init__()
        self.sim.physics = SpatialPhysicsCfg()
        self.events.randomize_rigid_body_material = EventTermCfg(
            func=sample_spatial_friction,
            mode='reset',
            params={'bands': ((.2, .35), (.35, .5), (.5, .8), (.8, 1.2))},
        )
