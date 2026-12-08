"""Common interface of the adversarial samplers used in robust training.

A sampler draws one perturbation per row of r_hat and returns a
src.adversary.Samples (actions, log_prob, weights). It never sees the hedger
directly: the target's loss_fn follows the current hedger.
"""

import torch

from src.adversary import Samples


class Sampler:
    """Every sampler (exact, prior, GFlowNet, MCMC, WRAP) exposes sample and update."""

    def sample(self, r_hat, target):
        """Samples with actions (B, T), one perturbation per row of r_hat (B, T)."""
        raise NotImplementedError

    def update(self, target):
        """Adapt the sampler to the current target (a GFlowNet retrains here). No-op by default."""


class NoShockSampler(Sampler):
    """Always the zero path (no adversary): fine-tuning on clean windows with the robust loop."""

    def sample(self, r_hat, target):
        B, T = r_hat.shape
        return Samples(
            torch.zeros(B, T, dtype=torch.long), torch.zeros(B, dtype=r_hat.dtype)
        )
