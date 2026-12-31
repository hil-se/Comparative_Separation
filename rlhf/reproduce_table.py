"""Recalculate HelpSteer2 Table 10 from the eight archived checkpoints."""

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from fair_rlhf import (
    CP,
    exact_prompt_permutation,
    in_sample_csep,
    preferred_length_relation,
)


def rows(model, filename):
    path = ROOT / "scores" / model["id"] / filename
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != model["score_sha256"][filename]:
        raise ValueError(f"Score file differs from the archive: {path}")
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def column(records, key):
    return np.asarray([row[key] for row in records])


def evaluate(model):
    responses = sorted(
        rows(model, "response_scores.jsonl"),
        key=lambda r: (r["prompt_id"], r["response_token_count"], r["response_id"]),
    )
    pairs = rows(model, "pair_scores.jsonl")
    left, right = (column(pairs, key) for key in ("left_score", "right_score"))
    labels = column(pairs, "preference_label")
    if not np.isin(labels, (-1, 1)).all():
        raise ValueError("Table 10 requires strict preferences")
    left_len, right_len = (column(pairs, key) for key in ("left_token_count", "right_token_count"))
    correct = labels * (left - right) > 0
    direction = preferred_length_relation(left_len, right_len, labels)
    test = exact_prompt_permutation(correct, direction, column(pairs, "prompt_id"))
    csep = in_sample_csep(
        column(responses, "helpfulness"), column(responses, "score"),
        column(responses, "response_token_count"),
    )
    # CP takes displayed order, whereas the exact test uses the winner's direction.
    keep = direction != 0
    groups = np.sign(left_len - right_len).astype(int)
    reference = CP(labels[keep], (left - right)[keep]).comparative_separation(groups[keep])
    result = {
        "treatment": model["label"],
        "preference_accuracy": float(correct.mean()),
        "csep_mdn": csep.value,
        "gap_pp": 100 * test.signed_gap,
        "d": reference.dc,
        "p_perm": test.p_value,
        "responses": len(responses),
        "preference_pairs": len(pairs),
        "unequal_length_pairs": int(keep.sum()),
        "n_longer": test.n_longer,
        "n_shorter": test.n_shorter,
        "correct_longer": test.correct_longer,
        "correct_shorter": test.correct_shorter,
    }
    # The historical manifest predates both the exact test and the MDN.
    # Check its unchanged quantities. The current CSV checks every field.
    for key in ("preference_accuracy", "d"):
        expected = model["expected"][key]
        if not math.isclose(result[key], expected, rel_tol=0, abs_tol=1e-10):
            raise AssertionError(f"{model['id']} {key}: {result[key]} != {expected}")
    return result


def check_table(results):
    with (ROOT / "result" / "helpsteer2_table.csv").open(newline="") as stream:
        expected = list(csv.DictReader(stream))
    for actual, saved in zip(results, expected, strict=True):
        if actual.keys() != saved.keys() or actual["treatment"] != saved["treatment"]:
            raise AssertionError(f"Unexpected Table 10 columns or model: {actual['treatment']}")
        for key, value in actual.items():
            if key == "treatment":
                continue
            # An absolute tolerance would accept zero for the smallest exact tails.
            if not math.isclose(value, float(saved[key]), rel_tol=1e-12,
                                abs_tol=1e-8 if key == "csep_mdn" else 0):
                raise AssertionError(f"{actual['treatment']} {key}: {value} != {saved[key]}")


def main():
    import torch

    torch.set_num_threads(1)
    manifest = json.loads((ROOT / "manifest.json").read_text())
    results = [evaluate(model) for model in manifest["models"]]
    check_table(results)
    output = ROOT / "output" / "helpsteer2_table.csv"
    output.parent.mkdir(exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print(f"{'Treatment':28} Accuracy    Csep  Gap (pp)        d   p_perm")
    for row in results:
        p = row["p_perm"]
        display_p = "<0.0001" if p < 0.0001 else f"{p:.4f}"
        print(f"{row['treatment']:28} {100*row['preference_accuracy']:7.2f}%  "
              f"{row['csep_mdn']:.4f}  {row['gap_pp']:+8.2f}  {row['d']:+7.4f}  {display_p:>7}")
    print(f"Verified {len(results)} rows against Table 10. Saved {output}")


if __name__ == "__main__":
    main()
