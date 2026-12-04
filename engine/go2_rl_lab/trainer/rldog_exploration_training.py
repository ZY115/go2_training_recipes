from torch.distributions import Normal
def scaled_distribution(policy, latent_and_obs):
    type(policy)._update_distribution(policy, latent_and_obs)
    if policy.exploration_scale != 1.:
        distribution = policy.distribution
        policy.distribution = Normal(distribution.mean, distribution.stddev * policy.exploration_scale)
