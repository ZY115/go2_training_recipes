from types import MethodType
import torch
from rsl_rl.moe_cts.algorithm import MoECTS
from rldog_exploration_training import scaled_distribution
from rldog_observation_alignment import aligned_observations, latest_frame


class FullLearningMoECTS(MoECTS):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        assert not self.is_multi_gpu
        self.policy.teacher_encoder.requires_grad_(True)
        self.policy.student_moe_encoder.requires_grad_(True)
        self.policy.exploration_scale=.5
        self.policy._update_distribution=MethodType(scaled_distribution,self.policy)
        self.alignment_checked=False
        print('[FULL_LEARNING] actor=True critic=True teacher_encoder=True student_encoder=True reference_action_losses=False actor_inputs=450 actions=12',flush=True)

    def act(self,obs):
        obs=aligned_observations(obs)
        actions=super().act(obs)
        if not self.alignment_checked:
            stored=self.transition.observations
            assert torch.equal(stored['single_obs'],latest_frame(stored['policy']))
            expected=self.policy.std.detach()*.5
            assert torch.allclose(self.transition.action_sigma,expected.expand_as(self.transition.action_sigma))
            print('[FULL_ALIGNMENT] stored_exact=True exploration_rollout_update_same=True',flush=True)
            self.alignment_checked=True
        return actions
