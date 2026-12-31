"""Refit paired MDNs from public scores or check a subset of the bootstrap.

Examples from the repository root (draw indices start at zero, stop is exclusive):
  python revision/mdn_bootstrap.py --rule original --stop 1
  python revision/mdn_bootstrap.py --stop 10000 --cache results
  python revision/mdn_bootstrap.py --cache results --pack results/draws.npz
"""

import argparse
import csv
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "rlhf"
sys.path.insert(0, str(ROOT / "src"))
from fair_rlhf.mdn import SEEDS, signed_gains

PANEL = {"original": 10000, "strip": 2000, "strip_casefold": 2000}
FIRST = 10000
BOOT_SEED = 20261221
ARCHIVE = HERE / "mdn_draws.npz"


def read_panel():
    """Return prompt IDs, checkpoint IDs, covariates and all eight score columns."""
    models = json.loads((ROOT / "manifest.json").read_text())["models"]
    columns = []
    basis = None
    for model in models:
        name = "response_scores.jsonl"
        data = (ROOT / "scores" / model["id"] / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != model["score_sha256"][name]:
            raise ValueError("Unexpected response file for " + model["id"])
        rows = sorted(
            map(json.loads, data.splitlines()),
            key=lambda r: (r["prompt_id"], r["response_token_count"], r["response_id"]),
        )
        common = [
            (
                r["prompt_id"],
                r["response_id"],
                r["helpfulness"],
                r["response_token_count"],
            )
            for r in rows
        ]
        if columns and common != basis:
            raise ValueError("Misaligned responses across checkpoints")
        basis = common
        columns.append([r["score"] for r in rows])
    ids = np.array([m["id"] for m in models])
    prompts = np.array(sorted({r[0] for r in basis}))
    np.testing.assert_array_equal(np.repeat(prompts, 2), [r[0] for r in basis])
    if len(prompts) != 912 or len(ids) != 8:
        raise ValueError("Unexpected score panel")
    y, length = np.array([r[2:] for r in basis], dtype=float).T
    return prompts, ids, y, length, np.array(columns).T.copy()


def retained(prompts, rule):
    with (HERE / "prompt_exclusions.csv").open() as stream:
        exclusions = list(csv.DictReader(stream))
    drop = {row["prompt_id"] for row in exclusions if row.get(rule) == "1"}
    if (
        not drop <= set(prompts)
        or len(drop) != {"original": 0, "strip": 3, "strip_casefold": 4}[rule]
    ):
        raise ValueError("Unexpected exclusions")
    return ~np.isin(prompts, list(drop))


def weights(keep, count=FIRST):
    """Reset PCG64 for each rule. Each row counts paired draws of retained prompts."""
    n = int(keep.sum())
    rng = np.random.Generator(np.random.PCG64(BOOT_SEED))
    result = np.zeros((count, len(keep)), dtype="<i4")
    for i in range(0, count, 200):
        part = result[i : i + 200]
        part[:, keep] = rng.multinomial(n, np.ones(n) / n, size=len(part))
    return result


def fingerprint(w):
    return hashlib.sha256(np.ascontiguousarray(w, dtype="<i4").tobytes()).hexdigest()


def refit(y, length, scores, w, seeds=SEEDS, **kwargs):
    """Repeat both responses, refit standardization and refit both densities."""
    take = np.repeat(np.arange(len(y)), np.repeat(w, 2))
    return signed_gains(y[take], scores[take], length[take], seeds=seeds, **kwargs)


def summarize(raw):
    per_start = np.maximum(0.0, raw)
    return per_start.mean(axis=0), per_start[0]


def load_draws(archive, rule, ids, w):
    """Verify checkpoint and draw order before matching these gains to paired d."""
    with np.load(archive, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["models"], ids)
        np.testing.assert_array_equal(f["seeds"], SEEDS)
        if f[rule + "_sha256"].item() != fingerprint(w):
            raise ValueError("Prompt multiplicities differ from the archived draws")
        means, first = f[rule + "_mean"], f[rule + "_first"]
    for x, n in ((means, PANEL[rule]), (first, FIRST)):
        if x.shape != (n, len(ids)) or not np.isfinite(x).all() or (x < 0).any():
            raise ValueError("Invalid MDN draw estimates")
    return means, first


def save_archive(path, ids, draws):
    """Each rule maps to (multiplicity checksum, panel means, first-start gains)."""
    entries = {"models": ids, "seeds": np.array(SEEDS)}
    for rule, (digest, means, first) in draws.items():
        entries[rule + "_sha256"] = digest
        entries[rule + "_mean"] = means
        entries[rule + "_first"] = first
    with path.open("xb") as stream:
        np.savez_compressed(stream, **entries)


def cache_path(folder, rule, i):
    return folder / f"{rule}-{i:05d}.npz"


def cached(folder, rule, i, w, ids):
    with np.load(cache_path(folder, rule, i), allow_pickle=False) as f:
        if f["sha256"].item() != fingerprint(w):
            raise ValueError(f"Different prompts in {rule} draw {i}")
        np.testing.assert_array_equal(f["models"], ids)
        n = len(SEEDS) if i < PANEL[rule] else 1
        np.testing.assert_array_equal(f["seeds"], SEEDS[:n])
        gains = f["signed"]
        if gains.shape != (n, len(ids)) or not np.isfinite(gains).all():
            raise ValueError(f"Invalid fits for {rule} draw {i}")
        return gains


def pack(folder, path, ids, prompts):
    draws = {}
    for rule, count in PANEL.items():
        w = weights(retained(prompts, rule))
        means = np.empty((count, len(ids)))
        first = np.empty((FIRST, len(ids)))
        for i, row in enumerate(w):
            mean, first[i] = summarize(cached(folder, rule, i, row, ids))
            if i < count:
                means[i] = mean
        draws[rule] = fingerprint(w), means, first
    save_archive(path, ids, draws)
    print("Wrote", path)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--rule", choices=tuple(PANEL))
    p.add_argument("--start", type=int, default=0)
    p.add_argument(
        "--stop", type=int, default=1, help="Exclusive upper draw index (default 1)"
    )
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument(
        "--batch-size", type=int, default=1, help="Initializations per PyTorch batch"
    )
    p.add_argument(
        "--library", type=Path, help="Use a locally built mdn_cpu shared library"
    )
    p.add_argument("--jobs", type=int, default=1, help="Parallel draws with --library")
    p.add_argument("--cache", type=Path, help="Save or resume signed gains per draw")
    p.add_argument(
        "--pack", type=Path, help="Assemble a new archive from a complete cache"
    )
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument(
        "--no-check",
        action="store_true",
        help="Refit without reading archived estimates",
    )
    args = p.parse_args()
    if not 0 <= args.start < args.stop <= FIRST or args.batch_size < 1:
        p.error("Specify a valid draw range and positive batch size")
    if (args.pack or args.no_check) and not args.cache:
        p.error("--pack and --no-check require --cache")
    if args.jobs < 1 or (args.jobs > 1 and not args.library):
        p.error("Multiple workers require --library")
    if args.library and (args.device != "cpu" or args.batch_size != 1):
        p.error("--device and --batch-size are for the PyTorch backend")
    prompts, ids, y, length, scores = read_panel()
    if args.pack:
        return pack(args.cache, args.pack, ids, prompts)
    if args.cache:
        args.cache.mkdir(exist_ok=True, parents=True)
    import torch

    torch.set_num_threads(1)
    if args.library:
        from mdn_cpu import load, params, refit_cpu

        load(args.library)
        params(SEEDS)
        params(SEEDS[:1])

    def refit_rule(rule):
        w = weights(retained(prompts, rule))
        means = first = None
        if not args.no_check:
            means, first = load_draws(args.archive, rule, ids, w)

        def process(i):
            starts = SEEDS if i < PANEL[rule] else SEEDS[:1]
            dest = cache_path(args.cache, rule, i) if args.cache else None
            if dest and dest.exists():
                raw = cached(args.cache, rule, i, w[i], ids)
            else:
                if args.library:
                    raw = refit_cpu(args.library, y, length, scores, w[i], starts)
                else:
                    raw = refit(
                        y,
                        length,
                        scores,
                        w[i],
                        starts,
                        device=args.device,
                        batch_size=args.batch_size,
                    )
                if dest:
                    tmp = dest.with_suffix(".tmp.npz")
                    np.savez(
                        tmp,
                        sha256=fingerprint(w[i]),
                        models=ids,
                        seeds=starts,
                        signed=raw,
                    )
                    tmp.replace(dest)
            if not args.no_check:
                mu, one = summarize(raw)
                np.testing.assert_allclose(one, first[i], rtol=0, atol=1e-8)
                if i < PANEL[rule]:
                    np.testing.assert_allclose(mu, means[i], rtol=0, atol=1e-8)
            return i

        with ThreadPoolExecutor(args.jobs) as pool:
            for i in pool.map(process, range(args.start, args.stop)):
                if i == args.start or (i + 1) % 20 == 0 or i == args.stop - 1:
                    print(
                        rule,
                        i + 1,
                        "of",
                        args.stop,
                        "saved" if args.no_check else "verified",
                        flush=True,
                    )

    for rule in [args.rule] if args.rule else PANEL:
        refit_rule(rule)


if __name__ == "__main__":
    main()
