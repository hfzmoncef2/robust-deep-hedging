"""Single-step projected WRAP baseline for one reference return window.

Maximize the first-order approximation of normalized loss minus jump cost
on the same discrete admissible support as the samplers. Not a sampler of P*.
"""
from dataclasses import dataclass
from math import isfinite
from time import perf_counter

import torch
from src.enumerate_paths import MIN_RETURN


@dataclass
class WrapResult:
    actions: torch.Tensor          # (1, T), integer action indices
    losses: torch.Tensor           # (1,), actual raw squared P&L
    weights: torch.Tensor          # (1,), unit weight for metric compatibility
    unique_actions: torch.Tensor
    unique_weights: torch.Tensor
    n_loss_evaluations: int
    n_gradient_evaluations: int     # gradients w.r.t. returns, not parameters
    elapsed_seconds: float
    clean_loss: float               # raw loss of unperturbed path
    predicted_gain: float          # first-order gain in penalized normalized loss
    realized_gain: float           # actual gain in penalized normalized loss


def projected_wrap(r_hat, shocks, hedger, D, f_scale, lam):
    """Return one deterministic scenario; no training or use of epsilon.

    The clean loss forward pass counts as one loss evaluation even when used
    for autograd. A distinct final scenario costs one additional forward pass.
    No extra evaluation is needed if the selected scenario is unperturbed.
    The caller supplies the same frozen hedger, scale and support as for IS/MCMC.
    Model training flags and existing parameter gradients are preserved.
    """
    start = perf_counter()
    f_scale, lam = float(f_scale), float(lam)
    if any(not isfinite(v) or v <= 0 for v in (f_scale, lam)):
        raise ValueError('f_scale and lam must be finite and positive')
    p = next(hedger.parameters())
    r = torch.as_tensor(r_hat, dtype=p.dtype, device=p.device).detach()
    s = torch.as_tensor(shocks, dtype=p.dtype, device=p.device).detach()
    if r.ndim != 1 or not r.numel() or not torch.isfinite(r).all() or (r <= -1).any():
        raise ValueError('r_hat must be a finite nonempty vector with returns > -1')
    if (s.ndim != 1 or s.numel() < 2 or not torch.isfinite(s).all()
            or s[0] != 0 or torch.unique(s).numel() != s.numel()):
        raise ValueError('shocks must contain zero first, then distinct finite nonzero values')
    T = r.numel()
    if not isinstance(D, int) or isinstance(D, bool) or not 0 <= D <= T:
        raise ValueError('require integer 0 <= D <= T')
    modes = [(m, m.training) for m in hedger.modules()]
    actions = torch.zeros((1, T), dtype=torch.long, device=p.device)
    n_loss, n_grad = 0, 0
    predicted = 0.0

    def evaluate(returns):
        nonlocal n_loss
        loss = hedger.loss(returns.unsqueeze(0))
        n_loss += 1
        if loss.shape != (1,) or not torch.isfinite(loss).all():
            raise ValueError('hedger.loss must return one finite loss per path')
        return loss

    try:
        hedger.eval()
        if D == 0:
            with torch.no_grad():
                clean = evaluate(r)
        else:
            # The model is fixed, but returns must remain differentiable.
            with torch.enable_grad():
                x = r.clone().requires_grad_(True)
                clean = evaluate(x)
                gradient, = torch.autograd.grad(clean.sum(), x)
                n_grad += 1
            if not torch.isfinite(gradient).all():
                raise ValueError('non-finite gradient with respect to returns')
            with torch.no_grad():
                perturbed = r[:, None] + s[None, 1:]
                valid = (torch.isfinite(perturbed) & (perturbed > -1)
                         & (perturbed >= MIN_RETURN))
                # Boundary checks use hedger dtype; scores use double precision.
                scores = gradient.double()[:, None] / f_scale * s[None, 1:].double() - lam
                if not torch.isfinite(scores).all():
                    raise ValueError('non-finite first-order scores')
                scores = scores.masked_fill(~valid, -torch.inf)
                best_scores, best_jumps = scores.max(dim=1)
                # Ties: first jump index, then earliest day (stable sort).
                days = torch.argsort(best_scores, descending=True, stable=True)[:D]
                days = days[best_scores[days] > 0]
                actions[0, days] = best_jumps[days] + 1
                predicted = float(best_scores[days].sum())
        with torch.no_grad():
            k = int((actions != 0).sum())
            clean = clean.detach()
            losses = evaluate(r + s[actions[0]]) if k else clean
            realized = (float(losses.item()) - float(clean.item())) / f_scale - lam * k
            if not isfinite(realized) or not isfinite(predicted):
                raise ValueError('non-finite objective gain')
            weights = torch.ones(1, dtype=torch.float64, device=p.device)
    finally:
        for module, mode in modes:
            module.training = mode
    # .item()/float above synchronize the computations relevant to this result.
    return WrapResult(actions, losses.detach(), weights, actions, weights,
                      n_loss, n_grad, perf_counter() - start,
                      float(clean.item()), predicted, realized)