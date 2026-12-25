"""Activation-aware weight optimization on a caller-supplied quantization grid.

AWQ searches a channel rescaling (Lin et al., arXiv:2306.00978).
GPTQ compensates rounding errors in activation order (Frantar et al.,
arXiv:2210.17323, Algorithm 1). Neither assumes a particular weight format.
"""

import torch


def awq(weights, gram, mean_abs, round_weight, *, steps=20):
    """Minimize summed output error over every consumer of the rescaled edge."""
    best = float("inf")
    choice = None
    for step in range(steps):
        alpha = step / steps
        scale = mean_abs.pow(alpha).clamp_min(1.e-4)
        scale = scale / (scale.max() * scale.min()).sqrt()
        loss = 0.
        for weight in weights:
            candidate = (weight.float() * scale).to(weight.dtype)
            delta = (round_weight(candidate) - candidate.float()) / scale
            loss += float(((delta @ gram) * delta).sum())
        if loss < best:
            best = loss
            choice = scale, alpha
    if choice is None:
        raise ValueError("no finite AWQ candidate")
    return choice


def gptq(weight, gram, round_column, *, block=128, damping=0.01):
    """Round columns on a fixed grid and propagate their errors in blocks."""
    h = gram.to(torch.float64, copy=True)
    unseen = h.diagonal() == 0
    h[unseen, unseen] = 1.
    order = h.diagonal().argsort(descending=True)
    h = h[order][:, order]
    # Finite-precision calibration can leave the Gram matrix slightly
    # indefinite. Increase damping only if the factorization fails.
    penalty = damping * h.diagonal().mean()
    for multiplier in (1, 10, 100):
        damped = h.clone()
        damped.diagonal().add_(penalty * multiplier)
        chol, error = torch.linalg.cholesky_ex(damped)
        if not error:
            upper, error = torch.linalg.cholesky_ex(torch.cholesky_inverse(chol), upper=True)
            if not error:
                factor = upper.float()
                break
    else:
        raise ValueError("could not factor the damped GPTQ calibration matrix")
    w = weight.float()[:, order]
    w[:, unseen[order]] = 0.
    for start in range(0, w.shape[1], block):
        stop = min(start + block, w.shape[1])
        errors = torch.empty_like(w[:, start:stop])
        for j in range(start, stop):
            rounded = round_column(w[:, j])
            error = (w[:, j] - rounded) / factor[j, j]
            w[:, j] = rounded
            w[:, j+1:stop] -= torch.outer(error, factor[j, j+1:stop])
            errors[:, j-start] = error
        w[:, stop:] -= errors @ factor[start:stop, stop:]
    return w[:, order.argsort()].to(weight.dtype)
