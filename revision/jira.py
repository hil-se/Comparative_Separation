"""Issue-resampled contrasts for two fixed Jira models on a common test set."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent


def weights(a, y):
    """Ratio of marginal to joint training densities, radius 0.5."""
    x = np.column_stack([a, y]).astype(float)
    d = (x[:, None, :] - x[None, :, :]) / x.std(axis=0)
    wa, wy = (abs(d) < 0.5).sum(1).T
    w = wa * wy / ((d**2).sum(axis=2) < 0.25).sum(axis=1)
    return w / w.mean()


def read_inputs():
    path = HERE.parent / "regression/data/jirasoftware_filtered.csv"
    manifest = json.loads((HERE / "jira_manifest.json").read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["dataset_sha256"]
    assert (
        hashlib.sha256((HERE / "jira.npz").read_bytes()).hexdigest()
        == manifest["arrays_sha256"]
    )
    data = pd.read_csv(path)
    with np.load(HERE / "jira.npz", allow_pickle=False) as f:
        z = dict(f)
    test = (data.split_mark == "test").to_numpy()
    np.testing.assert_array_equal(z["row_id"], np.flatnonzero(test))
    np.testing.assert_array_equal(test, z["test"])
    for key, col in [("y", "storypoint"), ("a", "is_internal")]:
        np.testing.assert_array_equal(data[col].to_numpy(), z[key])
    np.testing.assert_allclose(
        weights(z["a"][~test], z["y"][~test]), z["train_weights"], rtol=1.0e-6
    )
    assert len(data) == data.issuekey.nunique() == 284 and data.is_internal.sum() == 127
    assert data.description.isna().sum() == 50 and data.title.notna().all()
    truncated = z["untruncated_tokens"] > manifest["max_sequence_length"]
    assert truncated.sum() == 48 and truncated[test].sum() == 16
    return z, manifest, data


def tables():
    z, manifest, data = read_inputs()
    test = z["test"]
    names = ["baseline", "fairreweighing"]
    n = int(test.sum())
    a = z["a"][test]
    y = z["y"][test].astype(float)
    pred = {name: z[name].astype(float) for name in names}
    assert n == 65 and np.bincount(a).tolist() == [37, 28]
    for name in names:
        raw = (z["x"][test] @ z[name + "_kernel"] + z[name + "_bias"]).ravel()
        np.testing.assert_allclose(raw, pred[name], atol=5.0e-6, rtol=1.0e-6)

    def loglik(x):
        model = LogisticRegression(max_iter=2000).fit(x, a)
        return model.predict_log_proba(x)[np.arange(len(a)), a].sum()

    base = loglik(y[:, None])
    b = 10000
    seed = 20261221
    rng = np.random.default_rng(seed)
    sample = rng.integers(0, n, size=(b, n))
    count = np.stack([np.bincount(row, minlength=n) for row in sample])
    assert np.all(count.sum(axis=1) == n)
    # Include the unweighted estimate in row zero. Every distinct unordered
    # pair of issues with unequal labels occurs once, larger target first.
    count = np.vstack([np.ones(n, dtype=int), count])
    i, j = np.where(y[:, None] > y[None, :])
    codes = 2 * a[i] + a[j]
    cells = {"10": 2, "01": 1, "11": 3, "00": 0}
    assert len(i) == 1703
    assert [(codes == c).sum() for c in cells.values()] == [602, 265, 300, 536]
    results = {}
    for name, s in pred.items():
        assert np.isfinite(s).all() and not (s[i] == s[j]).any()
        joint = loglik(np.column_stack((y, s)))
        results[name] = dict(
            model=name,
            MAE=np.mean(abs(y - s)),
            Pearson=pearsonr(y, s).statistic,
            Spearman=spearmanr(y, s).statistic,
            Isep=(joint - base) / -base,
        )
    rates = {name: {} for name in names}
    for k, c in cells.items():
        u, v = i[codes == c], j[codes == c]
        weights = count[:, u] * count[:, v]
        denominator = weights.sum(axis=1)
        assert np.all(denominator > 0)
        for name, s in pred.items():
            rates[name][k] = (weights @ (s[u] > s[v]).astype(int)) / denominator
            results[name]["n_" + k] = len(u)
            results[name]["rate_" + k] = float(rates[name][k][0])
            # Direct recomputation from reindexed issues in the first 10 draws.
            for kdraw, idx in enumerate(sample[:10]):
                m, t = np.where(y[idx, None] > y[idx][None, :])
                keep = (2 * a[idx[m]] + a[idx[t]]) == c
                acc = np.mean(s[idx[m[keep]]] > s[idx[t[keep]]])
                np.testing.assert_allclose(acc, rates[name][k][kdraw + 1])

    change = "paired_FR_minus_baseline"
    results[change] = dict(model=change)
    for kind, c1, c2 in [("cross", "10", "01"), ("within", "11", "00")]:
        gaps = [100 * (rates[m][c1] - rates[m][c2]) for m in names]
        for name, gap in zip(names + [change], gaps + [gaps[1] - gaps[0]]):
            lo, hi = np.percentile(gap[1:], [2.5, 97.5])
            results[name].update(
                {kind + "_gap_pp": gap[0], kind + "_lo_pp": lo, kind + "_hi_pp": hi}
            )
    return {"table9": pd.DataFrame(results.values())}
