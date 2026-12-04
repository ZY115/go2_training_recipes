from pathlib import Path
import json
import torch
from isaaclab_tasks.utils import resolve_task_config
import go2_rl_lab.tasks
from rsl_rl.utils import resolve_callable
from rldog_full_learning import FullLearningMoECTS
from rldog_lateral_tracking import post_contact_lateral_tracking
from rldog_radar_closing import radar_early_contact_penalty
from recipes import LAB, WALK, WEIGHTS

config=json.loads((WALK/'ppo.json').read_text())
env,agent=resolve_task_config('go2-stairs-spatial-friction','rsl_rl_cfg_entry_point',overrides=[*config['overrides'],'physics=newton_mjwarp'])
assert resolve_callable(env.rewards.track_lin_vel_xy_exp.func)==post_contact_lateral_tracking
assert resolve_callable(env.rewards.radar_clearance.func)==radar_early_contact_penalty
assert resolve_callable(agent.algorithm.class_name)==FullLearningMoECTS
assert Path(env.scene.robot.spawn.usd_path).resolve().is_relative_to(LAB)
checkpoint=torch.load(WEIGHTS/'four_hour.pt',map_location='cpu',weights_only=False)
assert checkpoint['iter']==102685 and 'optimizer_state_dict' in checkpoint
print('Walking task, reward functions, terrain config and four-hour checkpoint verified.')
from tensordict import TensorDict
from rsl_rl.moe_cts.exporter import OnnxMoeCtsExporter
obs=TensorDict({key:torch.zeros(1,n) for key,n in [('policy',450),('critic',275),('single_obs',45)]},batch_size=[1])
params=agent.policy.to_dict()
actor=resolve_callable(params.pop('class_name'))(obs,agent.obs_groups,12,**params)
def check_output():
    export=OnnxMoeCtsExporter(actor,actor.actor_obs_normalizer,actor.single_obs_normalizer,False)
    with torch.no_grad():
        action=export(obs['policy'])
    assert action.shape==(1,12) and torch.isfinite(action).all()
check_output()
actor.load_state_dict(checkpoint['model_state_dict'],strict=True)
check_output()
print('Random and four-hour walking networks both map 450 inputs to 12 joint commands.')
