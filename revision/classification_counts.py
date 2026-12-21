"""Reproduce the study's 6,000 fits, then measure disjoint-pair sensitivity.

Run from any directory. Specify a new output file. The default experiment uses
the repository's order, stratification, transformations, weights and estimator.
A separate RNG for matchings leaves the archived sampling sequence untouched.
All saved counts use order [+1,+0,-1,-0] or [10,01,11,00], with correct
classifications / strict orderings in column 1. '+' denotes a positive label.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def counts(cell, correct):
    n = np.bincount(cell, minlength=4)
    k = np.bincount(cell[correct], minlength=4)
    return np.stack((n, k), axis=-1)


def pair_counts(y, pred, a, i, j):
    use = y[i] != y[j]
    i, j = i[use], j[use]
    u = np.where(y[i] == 1, i, j)
    v = np.where(y[i] == 1, j, i)
    code = np.array([3, 1, 0, 2])[2 * a[u] + a[v]]
    return counts(code, pred[u] > pred[v])


def main(repo, dest, repetitions):
    src = repo / "classification" / "src"
    sys.path.insert(0, str(src))
    os.chdir(src)
    from exp import Exp
    from metrics import Metrics

    if hasattr(pd.options.future, "infer_string"):
        pd.options.future.infer_string = False
    np.random.seed(0)
    rng = np.random.default_rng(20261221)
    out = {}
    for data in ["compas", "german"]:
        for treatment in ["None", "FairBalance", "Reweighing"]:
            experiment = Exp(data, treatment=treatment)
            reduced = None
            if data == "german":
                reduced = Exp(data, treatment=treatment)
                reduced.A = ["age"]
                out["without_a9_" + treatment + "_age"] = np.zeros(
                    (repetitions, 4, 4, 2), dtype=np.int32
                )
            # Cache the exact joint strata used in Exp.train_test_split.
            groups = {}
            for i, key in enumerate(
                zip(*[experiment.X[a] for a in experiment.A], experiment.y)
            ):
                groups.setdefault(key, []).append(i)
            group_idx = list(groups.values())
            for a in experiment.A:
                out[data + "_" + treatment + "_" + a] = np.zeros(
                    (repetitions, 4, 4, 2), dtype=np.int32
                )
            for run in range(repetitions):
                state = np.random.get_state() if run == 0 else None
                train, test = [], []
                for group in group_idx:
                    selected = list(
                        np.random.choice(group, len(group) // 2, replace=False)
                    )
                    train.extend(list(set(group) - set(selected)))
                    test.extend(selected)
                X = experiment.X.iloc[train].reset_index(drop=True)
                Xtest = experiment.X.iloc[test].reset_index(drop=True)
                ytrain, y = experiment.y[train], experiment.y[test]
                if run == 0:
                    np.random.set_state(state)
                    X_, T_, y_, t_ = experiment.train_test_split(test_size=0.5)
                    assert X.equals(X_) and Xtest.equals(T_)
                    assert np.array_equal(ytrain, y_) and np.array_equal(y, t_)
                n = len(y)
                experiment.data_preprocess(X)
                if treatment == "None":
                    weights = None
                else:
                    # Vectorization of preprocessor.py. Check against its implementation.
                    group = (
                        X[experiment.A[0]].to_numpy() * 2
                        + X[experiment.A[1]].to_numpy()
                    )
                    cell = 2 * group + ytrain
                    size_g = np.bincount(group)[group]
                    size_gy = np.bincount(cell)[cell]
                    if treatment == "FairBalance":
                        weights = size_g / size_gy / 2
                    else:
                        weights = np.bincount(ytrain)[ytrain] * size_g / size_gy
                        weights = weights * len(weights) / sum(weights)
                    if run == 0:
                        np.testing.assert_allclose(
                            weights, experiment.treat(X, ytrain), rtol=1e-13
                        )
                experiment.fit(X, ytrain, weights)
                pred = experiment.predict(Xtest)
                left = np.random.choice(n, size=2 * n, replace=True)
                right = np.random.choice(n, size=2 * n, replace=True)
                perm = rng.permutation(n)[: 2 * (n // 2)].reshape(-1, 2)
                assert len(np.unique(perm)) == 2 * (n // 2)
                for a in experiment.A:
                    g = Xtest[a].to_numpy()
                    record = out[data + "_" + treatment + "_" + a][run]
                    record[0] = counts(2 * (1 - y) + 1 - g, pred == y)
                    record[1] = pair_counts(y, pred, g, left, right)
                    record[2] = pair_counts(y, pred, g, perm[:, 0], perm[:, 1])
                    record[3] = pair_counts(y, pred, g, left[: n // 2], right[: n // 2])
                    if run in (0, 1, 2):
                        from scipy.special import ndtr

                        for ind, (i, j) in enumerate(
                            ((left, right), (perm[:, 0], perm[:, 1]))
                        ):
                            if (record[ind + 1, :, 0] == 0).any():
                                continue
                            calc = Metrics(y[i] - y[j], pred[i] - pred[j])
                            pc, _, pw, _ = calc.comparative_separation(
                                g[i], g[j], stats=False
                            )
                            m = record[ind + 1, :, 0]
                            rate = record[ind + 1, :, 1] / m
                            se = np.sqrt((rate * (1 - rate) / m).reshape(2, 2).sum(1))
                            np.testing.assert_allclose(
                                2 * ndtr(-np.abs(rate[::2] - rate[1::2]) / se),
                                [pc, pw],
                                atol=1e-12,
                            )
                if reduced is not None:
                    # Same train/test rows, pair draws and strata as the main run.
                    # Keep the estimator's RNG use out of the primary sequence.
                    saved = np.random.get_state()
                    x0, t0 = X.drop(columns="a9"), Xtest.drop(columns="a9")
                    reduced.data_preprocess(x0)
                    reduced.fit(x0, ytrain, reduced.treat(x0, ytrain))
                    p0, age = reduced.predict(t0), t0["age"].to_numpy()
                    rec = out["without_a9_" + treatment + "_age"][run]
                    rec[0] = counts(2 * (1 - y) + 1 - age, p0 == y)
                    rec[1] = pair_counts(y, p0, age, left, right)
                    rec[2] = pair_counts(y, p0, age, perm[:, 0], perm[:, 1])
                    rec[3] = pair_counts(y, p0, age, left[: n // 2], right[: n // 2])
                    np.random.set_state(saved)
                if (run + 1) % 250 == 0:
                    print(data, treatment, run + 1, flush=True)
            np.savez_compressed(dest, **out)
            print(data, treatment, n, "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    parser.add_argument("--repetitions", type=int, default=1000)
    args = parser.parse_args()
    if args.dest.suffix != ".npz":
        parser.error("use an .npz output path")
    if args.dest.exists():
        parser.error("choose an unused output path")
    args.dest.parent.mkdir(exist_ok=True, parents=True)
    main(Path(__file__).resolve().parents[1], args.dest.resolve(), args.repetitions)
