"""Common Phase 1 metrics. One reference window per call.

Actions are integer indices (0 = no shock). Probabilities must be aligned on
one support; use align_probabilities for empirical/weighted sampler outputs.
Losses passed to descriptive metrics are raw squared P&L by convention.
DRO gradients use loss / f_scale, with f_scale fixed and weights detached.
"""
from math import ceil, isfinite
import torch


def _vector(x, name, device=None):
    x = torch.as_tensor(x, dtype=torch.float64, device=device).detach()
    if x.ndim != 1 or not x.numel() or not torch.isfinite(x).all():
        raise ValueError(f'{name} must be a nonempty finite vector')
    return x


def _weights(weights, n, device):
    if n < 1:
        raise ValueError('at least one scenario is required')
    if weights is None:
        return torch.full((n,), 1 / n, dtype=torch.float64, device=device)
    w = _vector(weights, 'weights', device)
    if len(w) != n or (w < 0).any() or not torch.isclose(w.sum(), w.new_tensor(1.), atol=1e-7, rtol=1e-6):
        raise ValueError('weights must be nonnegative, aligned and sum to one')
    return w / w.sum()


def _actions(actions):
    a = torch.as_tensor(actions).detach()
    if a.ndim != 2 or min(a.shape) < 1 or a.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64) or (a < 0).any():
        raise ValueError('actions must be a nonempty (N,T) matrix of nonnegative integer indices')
    return a.long()


def align_probabilities(reference_actions, actions, weights=None):
    """Aggregate duplicate samples and align to unique reference rows; absent rows get zero.

    Raises if any sampled action is outside the reference support.
    """
    ref, a = _actions(reference_actions), _actions(actions)
    if ref.shape[1] != a.shape[1]:
        raise ValueError('action horizons differ')
    w = _weights(weights, len(a), a.device)
    lookup = {tuple(row): i for i, row in enumerate(ref.cpu().tolist())}
    if len(lookup) != len(ref):
        raise ValueError('reference actions must be unique')
    try:
        idx = [lookup[tuple(row)] for row in a.cpu().tolist()]
    except KeyError as exc:
        raise ValueError('sample outside reference support') from exc
    out = w.new_zeros(len(ref))
    out.scatter_add_(0, torch.tensor(idx, device=w.device), w)
    return out.to(ref.device)


def _pair(p_true, p_est):
    p = _vector(p_true, 'p_true')
    q = _weights(p_est, len(p), p.device)
    return _weights(p, len(p), p.device), q


def total_variation_distance(p_true, p_est):
    p, q = _pair(p_true, p_est)
    return float(0.5 * (p - q).abs().sum())


def kl_divergence(p_true, p_est, *, log_p_true=None):
    """KL(p_est || p_true); optional exact log probabilities avoid underflow.

    No smoothing. Positive estimated mass on a true zero gives infinity.
    """
    p, q = _pair(p_true, p_est)
    mask = q > 0
    if log_p_true is None:
        lp = p.log()
    else:
        lp = torch.as_tensor(log_p_true, dtype=p.dtype, device=p.device).detach()
        if lp.shape != p.shape or torch.isnan(lp).any() or (lp == torch.inf).any() or not torch.isclose(torch.logsumexp(lp, 0), p.new_tensor(0.), atol=1e-6, rtol=0) or not torch.allclose(lp.exp(), p, atol=1e-7, rtol=1e-6):
            raise ValueError('log_p_true must match normalized reference probabilities')
    return max(0., float((q[mask] * (q[mask].log() - lp[mask])).sum()))


def _grad_pair(g_true, g_est):
    g = _vector(g_true, 'g_true')
    h = _vector(g_est, 'g_est', g.device)
    if g.shape != h.shape:
        raise ValueError('gradient shapes differ')
    return g, h


def relative_gradient_error(g_true, g_est, *, atol=1e-12):
    """Relative L2 error; NaN when the reference norm is too small."""
    g, h = _grad_pair(g_true, g_est)
    if not isfinite(atol) or atol < 0:
        raise ValueError('atol must be finite and nonnegative')
    norm = g.norm()
    return float((h - g).norm() / norm) if norm > atol else float('nan')


def gradient_cosine_similarity(g_true, g_est, *, atol=1e-12):
    g, h = _grad_pair(g_true, g_est)
    if not isfinite(atol) or atol < 0:
        raise ValueError('atol must be finite and nonnegative')
    if g.norm() <= atol or h.norm() <= atol:
        return float('nan')
    return float(torch.dot(g / g.norm(), h / h.norm()).clamp(-1, 1))


def expected_hedging_loss(losses, weights=None):
    f = _vector(losses, 'losses')
    return float(torch.dot(f, _weights(weights, len(f), f.device)))


def high_loss_coverage(reference_actions, reference_losses, actions, *, quantile=0.95):
    """Fraction of distinct reference scenarios above the loss quantile visited.

    Unweighted support coverage; ties at the threshold are all included.
    """
    if not isfinite(quantile) or not 0 <= quantile <= 1:
        raise ValueError('quantile must be in [0,1]')
    ref = _actions(reference_actions)
    f = _vector(reference_losses, 'reference_losses', ref.device)
    if len(f) != len(ref):
        raise ValueError('reference losses and actions differ in length')
    visited = align_probabilities(ref, actions) > 0
    high = f >= torch.quantile(f, quantile)
    return float((visited & high).sum().double() / high.sum())


def jump_count_distribution(actions, weights=None, *, D=None):
    """P(number of jumps = k), k=0,...,D (default D=T)."""
    a = _actions(actions)
    D = a.shape[1] if D is None else D
    k = (a != 0).sum(1)
    if not isinstance(D, int) or not 0 <= D <= a.shape[1] or (k > D).any():
        raise ValueError('invalid D or action exceeds D')
    w = _weights(weights, len(a), a.device)
    return w.new_zeros(D + 1).scatter_add_(0, k, w)


def jump_timing_distribution(actions, weights=None):
    """Per-day marginal P(a_t != 0); sum equals expected number of jumps."""
    a = _actions(actions)
    w = _weights(weights, len(a), a.device)
    return (w[:, None] * (a != 0)).sum(0)


def jump_type_distribution(actions, weights=None, *, n_jump_types):
    """Relative frequencies of nonzero jump types 1,...,len(J).

    Normalized expected counts; all zeros when no jump occurs.
    """
    a = _actions(actions)
    if not isinstance(n_jump_types, int) or n_jump_types < 1 or (a > n_jump_types).any():
        raise ValueError('invalid number of jump types or action index')
    w = _weights(weights, len(a), a.device)
    counts = torch.stack([(w[:, None] * (a == j)).sum() for j in range(1, n_jump_types + 1)])
    return counts / counts.sum() if counts.sum() > 0 else counts


def failure_mode_statistics(actions, shocks, weights=None, *, late_days=None):
    """Weighted prevalence of structural proxies, not proof of hedging failure.

    Gap risk: any nonzero shock in last late_days (default ceil(10% of T)).
    Whipsaw: two consecutive nonzero shocks (ignoring zero days) of opposite signs.
    Categories may overlap. Filter to high-loss scenarios upstream if desired.
    """
    a = _actions(actions)
    s = _vector(shocks, 'shocks', a.device)
    if len(s) < 2 or s[0] != 0 or torch.unique(s).numel() != len(s) or (a >= len(s)).any():
        raise ValueError('shocks must be zero followed by distinct nonzero values')
    T = a.shape[1]
    late_days = max(1, ceil(.1 * T)) if late_days is None else late_days
    if not isinstance(late_days, int) or not 1 <= late_days <= T:
        raise ValueError('late_days must be in [1,T]')
    w = _weights(weights, len(a), a.device)
    gap = (a[:, -late_days:] != 0).any(1)
    last = torch.zeros(len(a), dtype=s.dtype, device=a.device)
    whip = torch.zeros(len(a), dtype=torch.bool, device=a.device)
    for t in range(T):
        sign = s[a[:, t]].sign()
        whip |= last * sign < 0
        last = torch.where(sign != 0, sign, last)
    return {'gap_risk': float(w[gap].sum()), 'whipsaw': float(w[whip].sum()),
            'no_jump': float(w[(a == 0).all(1)].sum())}


def estimated_dro_gradient(hedger, r_hat, shocks, actions, weights=None, *, f_scale, batch_size=256):
    """Weighted gradient of normalized loss, flattened in parameter order.

    No optimizer step, no .grad accumulation; restores requires_grad and module
    training flags. Uses hedger.loss(returns_batch) -> one raw loss per row.
    Weights (including P*) are held fixed, as required by the DRO gradient.
    Counts gradient-path evaluations separately in the calling benchmark.
    """
    if not isfinite(float(f_scale)) or float(f_scale) <= 0 or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError('invalid f_scale or batch_size')
    params = tuple(hedger.parameters())
    if not params:
        raise ValueError('hedger has no parameters')
    p = params[0]
    a = _actions(actions).to(p.device)
    r = torch.as_tensor(r_hat, dtype=p.dtype, device=p.device).detach()
    s = torch.as_tensor(shocks, dtype=p.dtype, device=p.device).detach()
    if r.shape != (a.shape[1],) or s.ndim != 1 or not s.numel() or not torch.isfinite(r).all() or not torch.isfinite(s).all() or (r <= -1).any() or s[0] != 0 or torch.unique(s).numel() != len(s) or (a >= len(s)).any():
        raise ValueError('invalid reference returns, shocks or action indices')
    w = _weights(weights, len(a), p.device)
    # Duplicate scenarios have identical gradients for a deterministic hedger.
    a, inverse = torch.unique(a, dim=0, return_inverse=True)
    w = w.new_zeros(len(a)).scatter_add_(0, inverse, w)
    keep = w > 0
    a, w = a[keep], w[keep]
    flags = [x.requires_grad for x in params]
    modes = [(m, m.training) for m in hedger.modules()]
    accum = [torch.zeros_like(x, dtype=torch.float64) for x in params]
    try:
        hedger.eval()
        for x in params:
            x.requires_grad_(True)
        with torch.enable_grad():
            for ab, wb in zip(a.split(batch_size), w.split(batch_size)):
                perturbed = r + s[ab]
                if not torch.isfinite(perturbed).all() or (perturbed <= -1).any():
                    raise ValueError('invalid perturbed returns')
                f = hedger.loss(perturbed)
                if f.shape != (len(ab),) or not torch.isfinite(f).all():
                    raise ValueError('hedger.loss must return one finite loss per path')
                objective = (f.double() * wb).sum() / float(f_scale)
                gs = torch.autograd.grad(objective, params, allow_unused=True)
                for dest, g in zip(accum, gs):
                    if g is not None:
                        dest.add_(g.detach().double())
    finally:
        for x, flag in zip(params, flags):
            x.requires_grad_(flag)
        for m, mode in modes:
            m.training = mode
    result = torch.cat([g.flatten() for g in accum])
    if not torch.isfinite(result).all():
        raise FloatingPointError('nonfinite gradient')
    return result


def exact_dro_gradient(hedger, r_hat, shocks, reference_actions, reference_probs, *, f_scale, batch_size=256):
    """Exact weighted gradient when the supplied support and P* are exhaustive."""
    a = _actions(reference_actions)
    if len(torch.unique(a, dim=0)) != len(a):
        raise ValueError('reference actions must be unique')
    return estimated_dro_gradient(hedger, r_hat, shocks, a, reference_probs,
                                  f_scale=f_scale, batch_size=batch_size)
