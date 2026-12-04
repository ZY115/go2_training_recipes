import math
import numpy as np
import torch
import trimesh

from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat
from go2_rl_lab.tasks.mixed.env_cfg import RobotEnvCfg
from go2_rl_lab.tasks.mixed.terrain import DirectMeshTerrainCfg
from go2_rl_lab.tasks.mixed.mdp.events import reset_root_state_uniform
from go2_rl_lab.tasks.mixed.mdp.rewards import undesired_contacts
from go2_rl_lab.cmd_utils.rl_gym_cmd import RLGymVelCommand
from go2_rl_lab.utils.terrains import get_assigned_terrain_masks
from go2_rl_lab.tasks.stairs.stop_commands import sample_flight_stops, apply_flight_stops


def stair_flight(difficulty, cfg):


    sx, sy = cfg.size
    low, high = cfg.height_range
    upper = low + (high-low) * max(.01, difficulty) if cfg.height_curriculum else high
    rise = np.random.uniform(low, upper)
    depth = np.random.uniform(.23, .31)
    count = np.random.randint(5, 21)
    first = cfg.first_step_x
    if first < .75:
        raise ValueError('Stair approach must contain the reset origin')
    end = first + count * depth
    if end + 1.5 > sx:
        raise ValueError('Stair flight does not fit with a landing')
    edges = [0., first] + [first + i * depth for i in range(1, count + 1)] + [sx]
    levels = [0.] + [i * rise for i in range(1, count + 1)] + [count * rise]
    if cfg.descending:
        levels = [count * rise] + [(count-i)*rise for i in range(1, count+1)] + [0.]
    meshes = []
    for left, right, height in zip(edges[:-1], edges[1:], levels):
        meshes.append(trimesh.creation.box(
            extents=(right-left, sy, height+.1),
            transform=trimesh.transformations.translation_matrix(((left+right)/2, sy/2, (height-.1)/2))))
    if np.random.random() < .5:
        width = np.random.uniform(.9, 1.5)
        for side in (-1, 1):
            height = count*rise+1.
            meshes.append(trimesh.creation.box(
                extents=(sx, .1, height),
                transform=trimesh.transformations.translation_matrix((sx/2,sy/2+side*(width/2+.05),height/2))))
    return meshes, np.array([first-.75, sy/2, count*rise if cfg.descending else 0.])


@configclass
class FlightCfg(DirectMeshTerrainCfg):
    function = stair_flight
    descending: bool = False
    height_range: tuple[float, float] = (.14, .23)
    height_curriculum: bool = True
    first_step_x: float = 2.0


def flight_mask(env):
    masks = get_assigned_terrain_masks(env)
    return masks['stair_flight_up'] | masks['stair_flight_down']


def reset_approach(env, env_ids, pose_range, velocity_range):

    if env_ids is None or isinstance(env_ids, slice):
        ids = torch.arange(env.num_envs, device=env.device)[env_ids or slice(None)]
    else:
        ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    mask = flight_mask(env)[ids]
    regular, flights = ids[~mask], ids[mask]
    if len(regular):
        reset_root_state_uniform(env, regular, pose_range, velocity_range)
    if len(flights):
        approach_x = getattr(env.cfg, 'flight_approach_x_range', (-.25, .25))
        lateral_y = getattr(env.cfg, 'flight_lateral_y_range', (-.3, .3))
        reset_root_state_uniform(env, flights,
                                 {'x': approach_x, 'y': lateral_y, 'yaw': (-math.pi/9, math.pi/9)}, {})


class FlightCommand(RLGymVelCommand):


    def _resample(self, env_ids):
        super()._resample(env_ids)
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        reset_ids = ids
        ids = ids[flight_mask(self._env)[ids]]
        old = self.velocity_command_b[ids, :2].clone()
        self._requested_velocity_command_b[ids, 0] = .3 + .5*torch.rand(len(ids), device=self.device)
        slow_probability = getattr(self._env.cfg, 'flight_slow_probability', 0.)
        if slow_probability > 0:
            slow = ids[torch.rand(len(ids), device=self.device) < slow_probability]
            self._requested_velocity_command_b[slow, 0] = .25 + .15*torch.rand(len(slow), device=self.device)
        self._requested_velocity_command_b[ids, 1:] = 0.
        sample_flight_stops(self, reset_ids, ids, getattr(self._env.cfg, 'flight_stop_probability', 0.),
                            getattr(self._env.cfg, 'flight_stop_duration_range', (1., 2.)))
        self._apply_terrain_command_limits(ids)
        self.commands_xy_accumulation[ids] += self.velocity_command_b[ids, :2] - old

    def _update_command(self):
        super()._update_command()
        mask = flight_mask(self._env)
        q = self.robot.data.root_quat_w.torch

        yaw = torch.atan2(2*(q[:,3]*q[:,2]+q[:,0]*q[:,1]), 1-2*(q[:,1]**2+q[:,2]**2))
        self.velocity_command_b[mask, 2] = torch.clamp(-yaw[mask], -.3, .3)
        apply_flight_stops(self, mask)


def radar_clearance_l2(env, margin=.08):


    robot = env.scene['robot']
    q = robot.data.root_quat_w.torch
    offset = torch.tensor([.293,0.,-.06], device=env.device).expand(env.num_envs,-1)
    point = robot.data.root_pos_w.torch + quat_apply(q, offset)
    hits = env.scene.sensors['height_scanner'].data.ray_hits_w.torch
    delta = hits - point[:,None,:]
    heading = yaw_quat(q)[:,None,:].expand(-1,hits.shape[1],-1)
    local = quat_apply_inverse(heading.reshape(-1,4), delta.reshape(-1,3)).reshape_as(delta)
    valid = torch.isfinite(hits).all(dim=-1)
    selected = valid & (local[:,:,0]>=-.06) & (local[:,:,0]<=.11) & (local[:,:,1].abs()<=.08)
    heights = torch.where(selected, hits[:,:,2], -torch.inf).amax(dim=1)

    clearance = torch.where(torch.isfinite(heights), point[:,2]-heights, torch.zeros_like(point[:,2]))
    return torch.clamp(margin-clearance, min=0., max=1.).square()


@configclass
class StairsA1Cfg(RobotEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 35.
        terrain = self.scene.terrain.terrain_generator
        terrain.size = (12.,9.)

        terrain.num_cols = 40
        terrain.sub_terrains['stair_flight_up'] = FlightCfg(proportion=.15)
        terrain.sub_terrains['stair_flight_down'] = FlightCfg(proportion=.10, descending=True)
        proportions = dict(stairs_up=.15, stairs_down=.10, stair_flight_up=.15,
                            stair_flight_down=.10, slope_up=.08, slope_down=.07,
                            obstacles=.05, flat=.15, wave=.05, rough_slope=.05,
                            wheels=.025, small_squares=.025)
        for name, cfg in terrain.sub_terrains.items():
            cfg.proportion = proportions[name]
        self.events.randomize_rigid_body_mass_base.params['mass_distribution_params'] = (0.,2.5)
        self.events.reset_base.func = reset_approach
        self.commands.base_velocity.class_type = FlightCommand
        for name in ('stair_flight_up','stair_flight_down'):
            self.commands.base_velocity.terrain_max_command_ranges[name] = {
                'lin_vel_x': (-.3,.8), 'lin_vel_y': (-.3,.3), 'ang_vel_yaw': (-.6,.6)}


@configclass
class StairsA2Cfg(StairsA1Cfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.radar_clearance = RewardTermCfg(func=radar_clearance_l2, weight=-5.)
        self.rewards.head_contacts = RewardTermCfg(
            func=undesired_contacts, weight=-2.,
            params={'threshold': 1., 'sensor_cfg': SceneEntityCfg('contact_forces', body_names=['Head_lower','Head_upper'])})
