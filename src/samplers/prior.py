"""Random-jump baseline: exact draws from the jump prior P0(a) ∝ exp(-n(a) / eps).

It is the limit of the Gibbs target P* when lam -> infinity: jumps arrive with
their historical frequency but are never aimed at the hedger's weak spots.
The sampling itself is src.adversary.sample_prior.
"""

from src.samplers.base import Sampler


class PriorSampler(Sampler):
    """Ignores target.loss_fn and target.lam; uses its shocks, D and epsilon."""

    def sample(self, r_hat, target):
        return target.sample_prior(r_hat)
