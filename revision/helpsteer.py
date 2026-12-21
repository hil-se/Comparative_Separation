"""Recompute Table 10 and fixed-checkpoint sensitivities from the public scores."""

import csv
import hashlib
import json
import sys
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from classification_summary import fixed_p
from scipy.stats import pearsonr, rankdata
from sklearn.model_selection import KFold

HERE = Path(__file__).resolve().parent
root = HERE.parent / "rlhf"
sys.path.insert(0, str(root / "src"))
from fair_rlhf.metrics import exact_prompt_permutation


def tables():
    scores = root / "scores"
    a = json.loads((root / "provenance/helpsteer2_audit.json").read_text())
    b = json.loads((root / "provenance/regression_data_manifest.json").read_text())
    c = json.loads((root / "provenance/composition_050_data_manifest.json").read_text())
    models = json.loads((root / "manifest.json").read_text())["models"]
    assert (
        a["experimental_split"]["seed"] == 1 and a["pairs"]["prompt_leakage_count"] == 0
    )
    assert (
        a["pairs_artifact"]["sha256"]
        == b["source"]["pair_sha256"]
        == c["source"]["pair_sha256"]
    )
    assert all(
        m["test_pairs_sha256"] == b["artifacts"]["test_pairs"]["sha256"]
        and m["test_sha256"] == b["artifacts"]["test"]["sha256"]
        for m in models
    )
    assert a["pairs"]["split_prompt_counts"] == dict(
        test=912, validation=912, train=7299, unassigned=0
    )
    assert b["split"]["train_responses"] == 14600
    assert (
        a["pairs"]["label_counts"]["left_preferred"]
        + a["pairs"]["label_counts"]["right_preferred"]
        - 695
        - c["artifacts"]["validation"]["rows"]
        == 5705
    )
    assert c["artifacts"]["train"]["rows"] == 2324 and c["normalization_audit"][
        "train_winner_length_counts"
    ] == dict(long=1162, short=1162)
    configs = [
        tomllib.loads(p.read_text()) for p in sorted((root / "configs").glob("*.toml"))
    ]
    assert len(configs) == 8
    print(
        "Step limits by objective",
        Counter(
            (cc["study"]["objective"], cc["training"]["max_steps"]) for cc in configs
        ),
    )
    assert all(
        cc["model"]["revision"] == a["tokenizer"]["revision"]
        and cc["model"]["head"] == "single_scalar_on_last_non_padding_token"
        for cc in configs
    )
    assert sum(cc["training"]["max_steps"] == 200 for cc in configs) == 7
    assert [m for m in models if m["id"] == "natural"][0]["checkpoint"] == "step-89"
    with (root / "result/helpsteer2_table.csv").open() as stream:
        tab = list(csv.DictReader(stream))

    def casefile(model, name):
        x = (scores / model["id"] / name).read_bytes()
        assert hashlib.sha256(x).hexdigest() == model["score_sha256"][name]
        return [json.loads(row) for row in x.splitlines()]

    matrices = []
    comparisons = []
    preference_hits = []
    score_ties = []
    for mi, model in enumerate(models):
        resp = casefile(model, "response_scores.jsonl")
        prefs = casefile(model, "pair_scores.jsonl")
        assert len(resp) == 1824 and len(prefs) == 695
        byid = defaultdict(list)
        for r in resp:
            byid[r["prompt_id"]].append(r)
        assert len(byid) == 912 and all(len(v) == 2 for v in byid.values())
        keys = sorted(byid)
        for k in keys:
            byid[k].sort(key=lambda x: (x["response_token_count"], x["response_id"]))
        order = [v for k in keys for v in byid[k]]
        common = [
            (
                r["prompt_id"],
                r["response_id"],
                r["response_token_count"],
                r["helpfulness"],
            )
            for r in order
        ]
        if not mi:
            basis = common
            y = np.array([r["helpfulness"] for r in order], float)
            length = np.array([r["response_token_count"] for r in order], float)
            assert set(y) == {0, 1, 2, 3, 4} and length.min() > 0
        else:
            assert common == basis
        signs = np.zeros(912, int)
        winners = np.zeros(912, int)
        score = np.array([r["score"] for r in order])
        assert np.isfinite(score).all()
        lookup = {k: i for i, k in enumerate(keys)}
        assert len(set(r["prompt_id"] for r in prefs)) == 695
        mask = []
        for r in prefs:
            k = r["prompt_id"]
            pairs = [
                (r[s + "_token_count"], r[s + "_score"]) for s in ["left", "right"]
            ]
            assert sorted(pairs) == sorted(
                (row["response_token_count"], row["score"]) for row in byid[k]
            )
            margin = (pairs[0][1] - pairs[1][1]) * r["preference_label"]
            assert r["correct"] == (margin > 0) and margin == r["signed_margin"]
            signs[lookup[k]] = int(
                np.sign(pairs[0][0] - pairs[1][0]) * r["preference_label"]
            )
            winners[lookup[k]] = int(margin > 0)
            mask.append(lookup[k])
        if mi == 0:
            groups = signs.copy()
            assert Counter(groups) == Counter({-1: 276, 1: 416, 0: 220})
        else:
            np.testing.assert_array_equal(signs, groups)
        delta = score[1::2] - score[::2]
        rating = np.sign(y[1::2] - y[::2])
        assert np.array_equal(
            (delta * signs > 0)[groups != 0], winners[groups != 0].astype(bool)
        )
        assert Counter((rating * groups)[groups != 0]) == Counter(
            {1: 573, 0: 110, -1: 9}
        )
        assert sum(length[np.array(mask) * 2] == length[np.array(mask) * 2 + 1]) == 3
        pref_indices = np.array(mask)
        commonrows = (signs != 0) & (rating != 0)
        for key, test, order_sign in [
            ("direct", signs != 0, signs),
            ("direct_common", commonrows, signs),
            ("rating_common", commonrows, rating),
        ]:
            plus = test & (order_sign == 1)
            minus = test & (order_sign == -1)
            n, n0 = int(plus.sum()), int(minus.sum())
            npos, nneg = int((delta[plus] > 0).sum()), int((delta[minus] < 0).sum())
            comparisons.append(
                dict(
                    model=model["label"],
                    reference=key,
                    longer=n,
                    shorter=n0,
                    correct_longer=npos,
                    correct_shorter=nneg,
                    gap_pp=100 * (npos / n - nneg / n0),
                )
            )

        assert abs(winners.sum() / 695 - float(tab[mi]["preference_accuracy"])) < 1e-14
        matrices.append(score)
        preference_hits.append(winners.copy())
        is_pref = np.zeros(912, bool)
        is_pref[pref_indices] = True
        score_ties.append(is_pref & (delta == 0))
        if not mi:
            strict = is_pref
        else:
            np.testing.assert_array_equal(strict, is_pref)
    all_scores = np.column_stack(matrices)
    # OLS log gain using unscaled Gram matrices of (intercept, rating, reward, token_count).
    z = np.stack(
        [
            np.ones_like(all_scores),
            np.broadcast_to(y[:, None], all_scores.shape),
            all_scores,
            np.broadcast_to(length[:, None], all_scores.shape),
        ],
        axis=2,
    )
    gram = (
        (z[:, :, :, None] * z[:, :, None, :])
        .reshape(912, 2, 8, 4, 4)
        .sum(1)
        .reshape(912, -1)
    )

    def score_gain(G, H):
        n = G[:, :, 0, 0]
        m = H[:, :, 0, 0]

        def ll(k):
            coef = np.linalg.solve(G[:, :, :k, :k], G[:, :, :k, 3:4])[..., 0]
            vec = np.zeros(G.shape[:3])
            vec[:, :, :k] = -coef
            vec[:, :, 3] = 1.0
            s2 = np.einsum("bmi,bmij,bmj->bm", vec, G, vec) / n
            assert (s2 > 0).all()
            rss = np.einsum("bmi,bmij,bmj->bm", vec, H, vec)
            return -0.5 * (m * np.log(s2) + rss / s2)

        return ll(3) - ll(2)

    folds = [
        idx
        for _, idx in KFold(n_splits=10, random_state=1234, shuffle=True).split(gram)
    ]
    deltas = all_scores[1::2] - all_scores[::2]

    def evaluate(W):
        total = (W @ gram).reshape(len(W), 8, 4, 4)
        gain = np.zeros((len(W), 8))
        for idx in folds:
            hold = (W[:, idx] @ gram[idx]).reshape(len(W), 8, 4, 4)
            gain += score_gain(total - hold, hold)
        responses = 2 * W.sum(axis=1, keepdims=True)
        cross = np.maximum(gain / responses, 0)
        ins = np.maximum(score_gain(total, total) / responses, 0)
        l = W[:, groups == 1]
        s = W[:, groups == -1]
        nl = l.sum(1, keepdims=True)
        ns = s.sum(1, keepdims=True)
        u = l @ (deltas[groups == 1, :] > 0) / nl
        v = s @ (deltas[groups == -1, :] < 0) / ns
        d = (u - v) / np.sqrt((nl * u * (1 - u) + ns * v * (1 - v)) / (nl + ns))
        return np.stack([d, cross, ins], axis=0)

    with (HERE / "prompt_exclusions.csv").open() as f:
        exclusion = list(csv.DictReader(f))
    assert len(exclusion) == 4 and {r["prompt_id"] for r in exclusion} <= set(keys)
    results = []
    ranks = []
    deletions = []
    for rule in ("original", "strip", "strip_casefold"):
        drop = {r["prompt_id"] for r in exclusion if r.get(rule) == "1"}
        keep = np.array([k not in drop for k in keys])
        n = int(keep.sum())
        assert (strict & keep).sum() == 695 - len(drop) and (
            (groups != 0) & keep
        ).sum() == 692 - len(drop)
        # Draw retained prompts jointly over the eight models. Copies of a
        # prompt always use its original held-out fold. Both OLS fits are redone.
        rng = np.random.default_rng(20261221)
        runs = [evaluate(keep[None, :].astype(float))]
        for _ in range(50):
            weights = np.zeros((200, 912))
            weights[:, keep] = rng.multinomial(n, np.ones(n) / n, size=len(weights))
            runs.append(evaluate(weights))
        d, cross, ins = np.concatenate(runs, axis=1)
        for j, m in enumerate(models):
            hits = preference_hits[j]
            plus = (groups == 1) & keep
            minus = (groups == -1) & keep
            u, v = int(plus.sum()), int(minus.sum())
            x, y0 = int(hits[plus].sum()), int(hits[minus].sum())
            prob = exact_prompt_permutation(
                hits[keep], groups[keep], np.array(keys)[keep]
            ).p_value
            np.testing.assert_allclose(prob, fixed_p(u, x, v, y0), atol=0, rtol=1e-9)
            gap = 100 * (x / u - y0 / v)
            results.append(
                dict(
                    rule=rule,
                    model=m["label"],
                    prompts=n,
                    strict=int((keep & strict).sum()),
                    correct=int(hits[keep].sum()),
                    accuracy=hits[keep & strict].mean(),
                    ties=int(score_ties[j][keep].sum()),
                    eligible=u + v,
                    n_long=u,
                    n_short=v,
                    correct_long=x,
                    correct_short=y0,
                    gap_pp=gap,
                    p_perm=prob,
                    reject=prob < 0.05,
                    d=d[0, j],
                    xfit=cross[0, j],
                    in_sample=ins[0, j],
                )
            )
            if rule == "original":
                assert tab[j]["treatment"] == m["label"]
                np.testing.assert_allclose(
                    [gap, prob, d[0, j], cross[0, j]],
                    [
                        float(tab[j][key])
                        for key in ("gap_pp", "p_perm", "d", "csep_xfit")
                    ],
                    atol=0,
                    rtol=1e-9,
                )
                # There are at most four distinct leave-one-out tables.
                for l, h, count in [
                    (1, 1, x),
                    (1, 0, u - x),
                    (0, 1, y0),
                    (0, 0, v - y0),
                ]:
                    if not count:
                        continue
                    val = fixed_p(u - l, x - l * h, v - (1 - l), y0 - (1 - l) * h)
                    deletions.append(
                        dict(
                            model=m["label"],
                            longer_removed=bool(l),
                            correct_removed=bool(h),
                            multiplicity=count,
                            p_perm=val,
                            changed=(val < 0.05) != (prob < 0.05),
                        )
                    )
        for kind, idx in [
            ("all_eight", list(range(8))),
            ("excluding_q0_q1", [0, 1, 2, 4, 5, 6]),
        ]:
            for method, scoreset in [("xfit", cross), ("in_sample", ins)]:
                x = abs(d[:, idx])
                zscore = scoreset[:, idx]
                rho = pearsonr(
                    rankdata(x, axis=1), rankdata(zscore, axis=1), axis=1
                ).statistic
                lo, hi = np.percentile(rho[1:], [2.5, 97.5])
                ranks.append(
                    dict(
                        rule=rule,
                        prompts=n,
                        subset=kind,
                        method=method,
                        pearson=pearsonr(x[0], zscore[0]).statistic,
                        spearman=rho[0],
                        lo=lo,
                        hi=hi,
                    )
                )
    return {
        "table10_checks": pd.DataFrame(results),
        "rank_intervals": pd.DataFrame(ranks),
        "reference_labels": pd.DataFrame(comparisons),
        "leave_one_out": pd.DataFrame(deletions),
    }
