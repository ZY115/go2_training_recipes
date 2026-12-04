import gymnasium as gym

gym.register(
    id='go2-stairs-friction', entry_point='isaaclab.envs:ManagerBasedRLEnv', disable_env_checker=True,
    kwargs={'env_cfg_entry_point': 'go2_rl_lab.tasks.stairs.friction_cfg:FrictionStairsCfg',
            'rsl_rl_cfg_entry_point': 'go2_rl_lab.tasks.mixed.rsl_rl_cfg:Go2MoECTSRunnerCfg'},
)

gym.register(
    id='go2-stairs-focused', entry_point='isaaclab.envs:ManagerBasedRLEnv', disable_env_checker=True,
    kwargs={'env_cfg_entry_point': 'go2_rl_lab.tasks.stairs.focused_cfg:FocusedStairsCfg',
            'rsl_rl_cfg_entry_point': 'go2_rl_lab.tasks.mixed.rsl_rl_cfg:Go2MoECTSRunnerCfg'},
)

for stage in ('a1', 'a2'):
    gym.register(
        id=f'go2-stairs-{stage}',
        entry_point='isaaclab.envs:ManagerBasedRLEnv',
        disable_env_checker=True,
        kwargs={
            'env_cfg_entry_point': f'go2_rl_lab.tasks.stairs.env_cfg:Stairs{stage.upper()}Cfg',
            'rsl_rl_cfg_entry_point': 'go2_rl_lab.tasks.mixed.rsl_rl_cfg:Go2MoECTSRunnerCfg',
        },
    )


gym.register(
    id='go2-stairs-spatial-friction', entry_point='isaaclab.envs:ManagerBasedRLEnv', disable_env_checker=True,
    kwargs={'env_cfg_entry_point': 'go2_rl_lab.tasks.stairs.spatial_friction_cfg:SpatialFrictionStairsCfg',
            'rsl_rl_cfg_entry_point': 'go2_rl_lab.tasks.mixed.rsl_rl_cfg:Go2MoECTSRunnerCfg'},
)
