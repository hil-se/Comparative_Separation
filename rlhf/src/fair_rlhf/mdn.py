"""In-sample conditional log gains for fixed HelpSteer2 reward scores.

The two networks estimate the density of the *same score*, conditional on
helpfulness alone or on helpfulness and response length.  No library RNG
state, checkpoint parameters or train/test assignments are changed.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

SEEDS = tuple(range(1790, 1890))
EPOCHS = 100


@dataclass(frozen=True)
class MDNResult:
    value: float
    raw_value: float
    negative_starts: int
    observations: int
    starts: int
    epochs: int = EPOCHS


@lru_cache(maxsize=128)
def _initial(seed):
    """One independent Xavier draw per weight matrix, shared across fits."""
    import torch

    rng = torch.Generator(device="cpu").manual_seed(seed)
    weights = []
    for fan_in, fan_out in ((2, 32), (32, 32), (32, 9)):
        w = torch.empty((fan_in, fan_out), dtype=torch.float32, device="cpu")
        torch.nn.init.xavier_uniform_(w, generator=rng)
        weights.extend(
            (w.double(), torch.zeros(1, fan_out, dtype=torch.float64, device="cpu"))
        )
    return tuple(weights)


def _normalize(quality, reward, token_count):
    x = np.asarray(quality, dtype=np.float64)
    a = np.asarray(token_count, dtype=np.float64)
    s = np.asarray(reward, dtype=np.float64)
    if s.ndim == 1:
        s = s[:, None]
    if (
        x.ndim != 1
        or a.shape != x.shape
        or x.size < 2
        or s.ndim != 2
        or s.shape[0] != len(x)
        or s.shape[1] == 0
    ):
        raise ValueError(
            "Expected aligned quality and length vectors and one or more score columns"
        )
    values = np.column_stack((x, a, s))
    if not np.isfinite(values).all():
        raise ValueError("Non-finite density input")
    scale = values.std(axis=0, ddof=0)
    if np.any(scale == 0):
        raise ValueError("Constant density input cannot be standardized")
    return (values - values.mean(axis=0)) / scale


def _one_batch(data, seeds, device):
    """Return one signed gain per initialization and checkpoint (all in nats)."""
    import torch

    m = data.shape[1] - 2
    z = torch.as_tensor(data, dtype=torch.float64, device=device)
    # Layout is (start, checkpoint, restricted/full, observation, input).
    design = torch.stack((z[:, :2], z[:, :2]))
    design[0, :, 1] = 0.0
    design = design.repeat(len(seeds) * m, 1, 1)
    target = z[:, 2:].T.repeat(len(seeds), 1).repeat_interleave(2, dim=0).unsqueeze(-1)
    parameters = []
    for group in zip(*map(_initial, seeds)):
        # Identical initial values, separate parameters AND optimizer moments.
        w = torch.stack(group).repeat_interleave(2 * m, dim=0).to(device)
        parameters.append(torch.nn.Parameter(w))
    optimizer = torch.optim.Adam(
        parameters,
        lr=0.003,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.001,
        foreach=False,
    )

    def mean_ll():
        h = design
        for i in (0, 2):
            h = torch.tanh(h.bmm(parameters[i]) + parameters[i + 1])
        logits, mu, raw = (h.bmm(parameters[4]) + parameters[5]).chunk(3, -1)
        sd = 0.05 + torch.nn.functional.softplus(raw)
        # The common Gaussian normalizing constant cancels in the contrast.
        terms = logits.log_softmax(-1) - sd.log() - 0.5 * ((target - mu) / sd).square()
        return torch.logsumexp(terms, dim=-1).mean(dim=-1)

    for _ in range(EPOCHS):
        optimizer.zero_grad(set_to_none=True)
        # Sum independent mean losses so batching never rescales weight decay.
        (-mean_ll().sum()).backward()
        optimizer.step()
    with torch.no_grad():
        ll = mean_ll().reshape(len(seeds), m, 2)
        return (ll[:, :, 1] - ll[:, :, 0]).cpu().numpy()


def signed_gains(
    quality,
    reward,
    token_count,
    *,
    seeds: Iterable[int] = SEEDS,
    device="cpu",
    batch_size=1,
):
    """Refit both networks on the supplied rows for each seed and score column.

    Returns an array shaped (number of starts, number of checkpoints).
    Duplicate rows are intentional when resampling prompts.  Refit the
    standardization on the rows in each draw. CPU float64 is the reference.
    """
    import torch

    data = _normalize(quality, reward, token_count)
    seeds = tuple(map(int, seeds))
    if not seeds or len(set(seeds)) != len(seeds) or batch_size < 1:
        raise ValueError("Use distinct initialization seeds and a positive batch size")
    with torch.inference_mode(False), torch.enable_grad():
        result = np.concatenate(
            [
                _one_batch(data, seeds[i : i + batch_size], device)
                for i in range(0, len(seeds), batch_size)
            ]
        )
    if not np.isfinite(result).all():
        raise ArithmeticError("Non-finite fitted log gain")
    return result


def in_sample_csep(quality, reward, token_count):
    """One fixed checkpoint. Clip the mean gain per start, then average."""
    if np.ndim(reward) != 1:
        raise ValueError(
            "Pass a single score vector or use signed_gains for multiple checkpoints"
        )
    raw = signed_gains(quality, reward, token_count, batch_size=4)[:, 0]
    return MDNResult(
        value=float(np.maximum(0.0, raw).mean()),
        raw_value=float(raw.mean()),
        negative_starts=int((raw < 0).sum()),
        observations=len(quality),
        starts=len(raw),
    )
