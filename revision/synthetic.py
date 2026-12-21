"""Tables 2–4. Use the simulation programs' cell probabilities and power method."""

import io
import re
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

SIM = Path(__file__).resolve().parents[1] / "simulations"
sys.path.insert(0, str(SIM))
from simulation import Simulate

# Historical simulation frequencies. The initial random state was not archived.
# Use independent seeded runs to check their Monte Carlo variability.
ARCHIVE = [
    [0.0960, 0.0961, 0.0977, 0.0965],
    [0.4772, 0.7349, 0.5042, 0.7776],
    [0.7856, 0.9683, 0.7254, 0.9447],
    [0.7879, 0.9697, 0.8210, 0.9811],
]


def sample(rng, rates, masses, n, critical):
    # Collapse the two endpoints into the eight cell/outcome categories plus
    # a ninth category for discarded reference ties. Prediction ties are misses.
    probs = np.column_stack((masses * rates, masses * (1 - rates))).ravel()
    probs = np.append(probs, max(0.0, 1 - probs.sum()))
    counts = rng.multinomial(n, probs / probs.sum(), size=10000)[:, :-1].reshape(
        -1, 4, 2
    )
    sizes = counts.sum(axis=2)
    assert (sizes > 0).all()
    p = counts[:, :, 0] / sizes
    variance = (p * (1 - p) / sizes).reshape(-1, 2, 2).sum(axis=2)
    assert (variance > 0).all()
    rejection = (np.abs(p[:, ::2] - p[:, 1::2]) > critical * np.sqrt(variance)).any(
        axis=1
    )
    return rejection.mean(), p[:, 0].mean(), p[:, 0].var(ddof=1)


def tables():
    rng = np.random.default_rng(20261221)
    rows = []
    contrasts = []
    for model in range(4):
        source = (SIM / f"test{model}.py").read_text()
        a = np.array(
            [float(x) for x in re.findall(r"^r[1-8]\s*=\s*([0-9.]+)", source, re.M)]
        )
        assert len(a) == 8 and np.isclose(a.sum(), 1)
        mass = a.reshape(4, 2).sum(1)
        u1, f1, u0, f0 = a[::2] / mass
        point = np.array([u1, u0, f1, f0])
        pairs = np.array([u1 * (1 - f0), u0 * (1 - f1), u1 * (1 - f1), u0 * (1 - f0)])
        cells = mass[[0, 2, 1, 3]]
        pair_cells = 2 * cells[[0, 1, 0, 1]] * cells[[3, 2, 2, 3]]
        contrasts.append(
            dict(
                classifier=model,
                **{f"r{i + 1}": p for i, p in enumerate(a)},
                delta_TPR=u1 - u0,
                delta_FPR=f1 - f0,
                cross=pairs[0] - pairs[1],
                within=pairs[2] - pairs[3],
            )
        )
        with redirect_stdout(io.StringIO()):
            sim = Simulate(a, alpha=0.05)
        cutoff = norm.isf(sim.alpha / 2)
        for j, n in enumerate((1000, 2000, 2000, 4000)):
            if j < 2:
                rates, masses, f = point, cells, sim.separation_positive_rate
            else:
                rates, masses, f = (
                    pairs,
                    pair_cells,
                    sim.comparative_separation_positive_rate,
                )
            with redirect_stdout(io.StringIO()):
                expected = f(n)
            var = (rates * (1 - rates) / (n * masses)).reshape(2, 2).sum(1)
            z = (rates[::2] - rates[1::2]) / np.sqrt(var)
            np.testing.assert_allclose(
                expected,
                1 - np.prod(norm.cdf(cutoff - z) - norm.cdf(-cutoff - z)),
                atol=1e-14,
            )
            observed, mean, v = sample(rng, rates, masses, n, cutoff)
            rows.append(
                dict(
                    classifier=model,
                    method="pointwise" if j < 2 else "pairs",
                    N=n,
                    expected=expected,
                    archived_simulation=ARCHIVE[model][j],
                    seeded_check=observed,
                    first_rate=rates[0],
                    first_variance_at_expected_count=rates[0]
                    * (1 - rates[0])
                    / (n * masses[0]),
                    first_mean_check=mean,
                    first_variance_check=v,
                )
            )
    return {"tables2_3": pd.DataFrame(contrasts), "table4": pd.DataFrame(rows)}
