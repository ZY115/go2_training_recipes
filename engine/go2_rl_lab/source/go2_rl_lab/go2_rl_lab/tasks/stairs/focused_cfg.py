from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.utils.configclass import configclass
from go2_rl_lab.tasks.stairs.env_cfg import StairsA2Cfg
from go2_rl_lab.tasks.stairs.clearance import ClearanceTerrainImporter, radar_surface_penalty, level_ground_nose_down, excessive_roll, support_speed_tracking


@configclass
class FocusedStairsCfg(StairsA2Cfg):

    flight_slow_probability: float = 0.
    flight_approach_x_range: tuple[float, float] = (-.25, .25)
    flight_lateral_y_range: tuple[float, float] = (-.3, .3)
    flight_stop_probability: float = 0.
    flight_stop_duration_range: tuple[float, float] = (1., 2.)
    reactive_speed_tracking: bool = False
    reactive_tracking_hold_s: float = 0.
    reactive_tracking_mode: str = 'interval'

    def __post_init__(self):
        super().__post_init__()
        terrain = self.scene.terrain.terrain_generator
        proportions = dict(stair_flight_up=.4, stair_flight_down=.15, stairs_up=.1,
                           stairs_down=.05, flat=.1, wave=.025, rough_slope=.025,
                           slope_up=.05, slope_down=.05, obstacles=.025, wheels=.0125, small_squares=.0125)
        terrain.num_cols = 80
        for name, cfg in terrain.sub_terrains.items():
            cfg.proportion = proportions[name]
            if name.startswith('stair_flight'):
                cfg.height_range = (.20, .24)
                cfg.height_curriculum = False
        self.scene.terrain.class_type = ClearanceTerrainImporter
        self.rewards.radar_clearance = RewardTermCfg(func=radar_surface_penalty, weight=-2., params={'margin': .05})
        self.rewards.head_contacts.weight = -10.
        self.rewards.level_ground_nose_down = RewardTermCfg(func=level_ground_nose_down, weight=0.)
        self.rewards.excessive_roll = RewardTermCfg(func=excessive_roll, weight=0.)
        feet = ['FL_foot', 'FR_foot', 'RL_foot', 'RR_foot']
        self.rewards.track_lin_vel_xy_exp = RewardTermCfg(
            func=support_speed_tracking, weight=2.,
            params={'command_name': 'base_velocity', 'std': .5,
                    'asset_cfg': SceneEntityCfg('robot', body_names=feet, preserve_order=True),
                    'sensor_cfg': SceneEntityCfg('contact_forces', body_names=feet, preserve_order=True)})
