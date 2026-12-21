"""Power benchmarks, agreement and matching sensitivity for the 1,000-split runs.

Column P = pointwise. R = 2n attempted pairs sampled with replacement.
D = floor(n/2) attempts without reuse. H = first floor(n/2) of R.
Results use proportions throughout. See README for scopes of the benchmarks.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri
from scipy.stats import hypergeom

crit = ndtri(0.975)


def wald(data):
    n, k = data[..., 0], data[..., 1]
    assert n.min() > 0
    p = k / n
    se = np.sqrt((p * (1 - p) / n).reshape(-1, 2, 2).sum(axis=-1))
    assert (se > 0).all()
    return (np.abs(p[:, ::2] - p[:, 1::2]) > crit * se).any(1)


def normal_joint(p, n):
    # Non-rejection probabilities for the two contrasts within each method.
    var = (p * (1 - p) / n).reshape(-1, 2, 2).sum(axis=2)
    z = (p[:, ::2] - p[:, 1::2]) / np.sqrt(var)
    return 1 - np.prod(ndtr(crit - z) - ndtr(-crit - z), axis=1)


def ordered(x):
    # u1, u0, v1, v0 -> u1*v0, u0*v1, u1*v1, u0*v0
    return x[:, [0, 1, 0, 1]] * x[:, [3, 2, 2, 3]]


@lru_cache(None)
def fixed_p(n1, k1, n2, k2):
    # Tail for |rate1-rate2| at least as large as the observation.
    N = n1 + n2
    K = k1 + k2
    delta = abs(N * k1 - n1 * K)
    if delta == 0:
        return 1.0
    lo = (n1 * K - delta) // N
    hi = (n1 * K + delta + N - 1) // N
    return float(hypergeom.cdf(lo, N, K, n1) + hypergeom.sf(hi - 1, N, K, n1))


def conditional(data):
    # Compare runs with all four cells present. Missing cells give no decision.
    good = (data[..., 0] > 0).all(axis=1)
    reject = np.zeros(len(data), bool)
    for i in np.flatnonzero(good):
        a, b, c, d = data[i].tolist()
        reject[i] = min(fixed_p(*a, *b), fixed_p(*c, *d)) < 0.05
    return reject, good


def rate(ind):
    return float(np.mean(ind))


def summarize(counts):
    result = {}
    for name in counts:
        arr = counts[name]
        P, R, D, H = arr.transpose(1, 0, 2, 3)
        assert len(P) == 1000
        n = P[:, :, 0]
        assert (n == n[0]).all()
        N = n.sum(axis=1, keepdims=True)
        rates = P[:, :, 1] / n
        # Predict each half using the other half's mean class-conditional
        # accuracies. Test counts are fixed by the stratification.
        left, right = np.split(rates, 2)
        alt = np.repeat(np.array([right.mean(0), left.mean(0)]), len(left), axis=0)
        pair_n = 2 * (2 * N) * ordered(n / N)
        reject_p = wald(P)
        reject_r = wald(R)
        exact_p, valid_p = conditional(P)
        exact_r, valid_r = conditional(R)
        assert valid_p.all() and valid_r.all()
        exact_d, valid_d = conditional(D)
        exact_h, valid_h = conditional(H)
        valid_both = valid_d & valid_h
        pwr_p = normal_joint(alt, n)
        pwr_r = normal_joint(ordered(alt), pair_n)
        conditional_r = normal_joint(ordered(rates), pair_n)
        result[name] = dict(
            N=int(N[0, 0]),
            cell_sizes_P=n[0].tolist(),
            mean_rates_P=rates.mean(0).tolist(),
            first_half=left.mean(0).tolist(),
            second_half=right.mean(0).tolist(),
            expected_sizes_R=pair_n[0].tolist(),
            smallest_expected_success_or_failure_R=float(
                np.min(pair_n * np.minimum(ordered(alt), 1 - ordered(alt)))
            ),
            expected_P=rate(pwr_p),
            observed_P=rate(reject_p),
            expected_R=rate(pwr_r),
            conditional_R=rate(conditional_r),
            observed_R=rate(reject_r),
            agreement_PR=rate(reject_p == reject_r),
            only_P=rate(reject_p & ~reject_r),
            only_R=rate(reject_r & ~reject_p),
            both_PR=rate(reject_p & reject_r),
            neither_PR=rate(~reject_p & ~reject_r),
            usable_D=int(valid_d.sum()),
            usable_H=int(valid_h.sum()),
            usable_both=int(valid_both.sum()),
            exact_D=rate(exact_d[valid_d]),
            exact_H=rate(exact_h[valid_h]),
            agreement_PD=rate((reject_p == exact_d)[valid_d]),
            exact_D_paired=rate(exact_d[valid_both]),
            exact_H_paired=rate(exact_h[valid_both]),
            retained_R=rate(R[:, :, 0].sum(1)),
            retained_D=rate(D[:, :, 0].sum(1)),
            mean_smallest_cell_D=rate(D[:, :, 0].min(1)),
        )
        for key, table, decisions in [("P", P, exact_p), ("R", R, exact_r)]:
            smallest = np.minimum(table[:, :, 1], table[:, :, 0] - table[:, :, 1]).min(
                axis=1
            )
            result[name].update(
                {
                    key + "_splits_below_5": int((smallest < 5).sum()),
                    key + "_splits_zero": int((smallest == 0).sum()),
                    key + "_exact": rate(decisions),
                }
            )
        result[name]["exact_agreement"] = rate(exact_p == exact_r)
    return result


HERE = Path(__file__).resolve().parent


def tables(file=HERE / "splits.npz"):
    """Recompute Table 6, its archival comparison, and both sensitivities."""
    old = pd.read_csv(
        HERE.parent / "classification/result/classification.csv", index_col=0
    )
    with np.load(file, allow_pickle=False) as data:
        results = summarize(data)
    primary = []
    sparse = []
    reduced = []
    for dataset, attr in [
        ("compas", "sex"),
        ("compas", "race"),
        ("german", "age"),
        ("german", "a9"),
    ]:
        for fit in ("None", "FairBalance", "Reweighing"):
            tags = dict(dataset=dataset, attribute=attr, fit=fit)
            row = results[f"{dataset}_{fit}_{attr}"]
            main = {
                **tags,
                **{
                    k: row[k]
                    for k in (
                        "N",
                        "observed_P",
                        "expected_P",
                        "observed_R",
                        "expected_R",
                        "conditional_R",
                        "agreement_PR",
                        "exact_H_paired",
                        "exact_D_paired",
                        "usable_both",
                    )
                },
            }
            legacy = dataset + "-" + ("sex" if attr == "a9" else attr)
            for key, label in [("P", "Separation"), ("R", "Comparative Separation")]:
                archived = float(old.loc[fit + "-" + label, legacy])
                main["archive_" + key] = archived
                main["change_" + key] = round(row["observed_" + key] - archived, 12)
            primary.append(main)
            sparse.append(
                {
                    **tags,
                    **{
                        k: row[k]
                        for k in (
                            "P_splits_below_5",
                            "P_splits_zero",
                            "observed_P",
                            "P_exact",
                            "R_splits_below_5",
                            "R_splits_zero",
                            "observed_R",
                            "R_exact",
                            "agreement_PR",
                            "exact_agreement",
                        )
                    },
                }
            )
            if dataset == "german" and attr == "age":
                for use_a9, m in [
                    (True, row),
                    (False, results[f"without_a9_{fit}_age"]),
                ]:
                    reduced.append(
                        dict(
                            fit=fit,
                            a9_features_and_weights=use_a9,
                            **{
                                k: m[k]
                                for k in (
                                    "observed_P",
                                    "observed_R",
                                    "agreement_PR",
                                    "exact_H_paired",
                                    "exact_D_paired",
                                    "usable_both",
                                )
                            },
                        )
                    )
    return {
        name: pd.DataFrame(records)
        for name, records in [
            ("table6", primary),
            ("sparse_cells", sparse),
            ("german_age", reduced),
        ]
    }
