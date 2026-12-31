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
import torch
from classification_summary import fixed_p
from mdn_bootstrap import ARCHIVE, PANEL, SEEDS, load_draws, refit, retained, weights
from scipy.stats import pearsonr, rankdata

HERE = Path(__file__).resolve().parent
root = HERE.parent / "rlhf"
sys.path.insert(0, str(root / "src"))
from fair_rlhf.metrics import exact_prompt_permutation


def tables(archive=ARCHIVE):
    torch.set_num_threads(1)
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
    deltas = all_scores[1::2] - all_scores[::2]
    ids = np.array([m["id"] for m in models])
    assert [models[i]["label"] for i in (3, 7)] == [
        "Comparative q=0",
        "Comparative q=1",
    ]

    def effect(W):
        # Each joint prompt draw uses its own pooled within-direction SD.
        W = W.astype(float)
        longer = W[:, groups == 1]
        shorter = W[:, groups == -1]
        nl = longer.sum(1, keepdims=True)
        ns = shorter.sum(1, keepdims=True)
        u = longer @ (deltas[groups == 1, :] > 0) / nl
        v = shorter @ (deltas[groups == -1, :] < 0) / ns
        result = (u - v) / np.sqrt((nl * u * (1 - u) + ns * v * (1 - v)) / (nl + ns))
        if not np.isfinite(result).all():
            raise ValueError("Undefined standardized difference in a resample")
        return result

    results = []
    ranks = []
    deletions = []
    starts = []
    sensitivity = []
    for rule in PANEL:
        keep = retained(keys, rule)
        n = int(keep.sum())
        assert (strict & keep).sum() == n - 217 and (
            (groups != 0) & keep
        ).sum() == n - 220
        d = effect(keep[None, :])[0]
        raw = refit(y, length, all_scores, keep.astype(int))
        clipped = np.maximum(raw, 0)
        point = clipped.mean(axis=0)
        for i, seed in enumerate(SEEDS):
            for j, model in enumerate(models):
                starts.append(
                    dict(
                        rule=rule,
                        seed=seed,
                        model=model["label"],
                        signed=raw[i, j],
                        clipped=clipped[i, j],
                    )
                )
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
                    d=d[j],
                    csep_mdn=point[j],
                    mean_signed=raw[:, j].mean(),
                    negative_starts=int((raw[:, j] < 0).sum()),
                    seed_1790=clipped[0, j],
                )
            )
            if rule == "original":
                assert tab[j]["treatment"] == m["label"]
                np.testing.assert_allclose(
                    [gap, prob, d[j]],
                    [float(tab[j][key]) for key in ("gap_pp", "p_perm", "d")],
                    atol=0,
                    rtol=1e-9,
                )
                np.testing.assert_allclose(
                    point[j], float(tab[j]["csep_mdn"]), atol=1e-8, rtol=0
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
        # Restore the same prompt multiplicities for d that generated the
        # archived MDN refits. Each row of both arrays is one paired resample.
        W = weights(keep)
        means, first = load_draws(archive, rule, ids, W)
        d_boot = effect(W)
        for kind, idx in [
            ("all_eight", list(range(8))),
            ("excluding_q0_q1", [0, 1, 2, 4, 5, 6]),
        ]:
            # A range over starting weights is a numerical sensitivity check.
            # It is not an interval for sampling or reward-model uncertainty.
            x0 = rankdata(abs(d[idx]))
            by_seed = pearsonr(
                np.broadcast_to(x0, (len(SEEDS), len(idx))),
                rankdata(clipped[:, idx], axis=1),
                axis=1,
            ).statistic
            sensitivity.append(
                {
                    "rule": rule,
                    "subset": kind,
                    "min_spearman": by_seed.min(),
                    "max_spearman": by_seed.max(),
                    "spearman_signed_mean": pearsonr(
                        x0, rankdata(raw[:, idx].mean(axis=0))
                    ).statistic,
                }
            )
            for method, observed, draws in [
                ("mdn_mean_100", point, means),
                ("mdn_seed_1790", clipped[0], first),
            ]:
                x = abs(np.vstack([d, d_boot[: len(draws)]])[:, idx])
                zscore = np.vstack([observed, draws])[:, idx]
                rho = pearsonr(
                    rankdata(x, axis=1), rankdata(zscore, axis=1), axis=1
                ).statistic
                if not np.isfinite(rho).all():
                    raise ValueError("Undefined rank correlation in a resample")
                lo, hi = np.percentile(rho[1:], [2.5, 97.5])
                ranks.append(
                    dict(
                        rule=rule,
                        prompts=n,
                        subset=kind,
                        method=method,
                        draws=len(draws),
                        pearson=pearsonr(x[0], zscore[0]).statistic,
                        spearman=rho[0],
                        lo=lo,
                        hi=hi,
                    )
                )
    return {
        "table10_checks": pd.DataFrame(results),
        "mdn_starts": pd.DataFrame(starts),
        "mdn_sensitivity": pd.DataFrame(sensitivity),
        "rank_intervals": pd.DataFrame(ranks),
        "reference_labels": pd.DataFrame(comparisons),
        "leave_one_out": pd.DataFrame(deletions),
    }
