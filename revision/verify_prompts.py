"""Rebuild the four flagged public test IDs and verify the released scores.

Pass a local directory with the three HelpSteer2 archives. Use --download to
fetch any missing files from the pinned public revision. No text is emitted.
"""

import argparse
import collections
import csv
import gzip
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
r = HERE.parent / "rlhf"
sys.path[:0] = [str(r / "src"), str(r / "scripts")]
from fair_rlhf.data import assign_prompt_splits, normalize_helpsteer2_pairs
from fair_rlhf.embeddings import stable_response_id
from prepare_helpsteer2_regression import _deduplicate_responses

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path)
parser.add_argument("--download", action="store_true")
args = parser.parse_args()
p = args.directory
base = "https://huggingface.co/datasets/nvidia/HelpSteer2/resolve/990b2711a36180dd19d9c94b8627844866f8982a/"
hashes = {
    "preference.jsonl.gz": "a5cd48600fb7a330cf0ccc8f59051e24e8f236907c379f42eff1ba18da55204b",
    "train.jsonl.gz": "c0d7e91d738d42e8a08070db26c4c09a9c7631308e1f0fd380ff43d130c9f713",
    "validation.jsonl.gz": "610eeb5289494d613c4c0f70aade2df8df0b499f3a24e76d232f74e6909d010a",
}
for file, digest in hashes.items():
    path = p / file
    if args.download and not path.exists():
        p.mkdir(parents=True, exist_ok=True)
        url = base + ("preference/" if file.startswith("preference") else "") + file
        with urllib.request.urlopen(url, timeout=90) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError("Downloaded data checksum failed for " + file)
        path.write_bytes(payload)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Unexpected file contents for " + file)


def read(name):
    with gzip.open(p / (name + ".jsonl.gz"), "rt", encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def pts():
    for name in ("train", "validation"):
        for row in read(name):
            yield {**row, "_source_split": name}


prov = r / "provenance"
meta = json.loads((prov / "helpsteer2_audit.json").read_text())
join = normalize_helpsteer2_pairs(pts(), read("preference"))
assert join.report.to_dict() == meta["alignment"]
pairs = assign_prompt_splits(join.pairs, seed=1)
by_split = {
    m: [x for x in pairs if x.split == m] for m in ("train", "validation", "test")
}
groups = {s: set(x.prompt_id for x in v) for s, v in by_split.items()}
ids = set.union(*groups.values())
assert len(ids) == sum(map(len, groups.values())) == 9123
other = collections.defaultdict(set)
for x in pairs:
    other[" ".join(x.prompt.casefold().split())].add(x.split)


def rid(p, t):
    return stable_response_id(p, t)


d = dict(
    pointwise=join.report.pointwise_rows,
    preference=join.report.preference_rows,
    aligned=join.report.aligned_pairs,
    exact_prompt_overlap=0,
    casefold_whitespace_cross_split_keys=sum(len(v) > 1 for v in other.values()),
    splits={},
)
for k, v in by_split.items():
    resp = {rid(x.prompt, t) for x in v for t in (x.response_left, x.response_right)}
    d["splits"][k] = dict(
        prompts=len(groups[k]),
        pairs=len(v),
        responses=len(resp),
        strict=sum(x.preference_label != 0 for x in v),
    )
    assert (
        len(groups[k]) == meta["pairs"]["split_prompt_counts"][k]
        and len(v) == meta["pairs"]["split_pair_counts"][k]
    )
assert d["splits"]["train"]["strict"] == 5705 and d["splits"]["test"]["strict"] == 695
assert d["splits"]["train"]["responses"] == 14600


def rows(f):
    return [json.loads(x) for x in f.read_text().splitlines()]


score = r / "scores"
saved = {
    y["response_id"]: y["response_token_count"]
    for y in rows(score / "regression" / "response_scores.jsonl")
}
data = []
for x in by_split["test"]:
    v = x.to_dict()
    for s in ("left", "right"):
        v["token_count_" + s] = saved[rid(x.prompt, v["response_" + s])]
    data.append(v)
expected, idx = _deduplicate_responses(data)
assert len(expected) == 1824 and len(idx) == 912
sig = hashlib.sha256()
for val in idx:
    sig.update((json.dumps(val, ensure_ascii=False, sort_keys=True) + "\n").encode())
d["test_pairs_sha256"] = sig.hexdigest()
assert (
    sig.hexdigest()
    == json.loads((prov / "regression_data_manifest.json").read_text())["artifacts"][
        "test_pairs"
    ]["sha256"]
)
strict = {x["pair_id"]: x for x in idx if x["preference_label"]}
for root in sorted(score.iterdir()):
    if not root.is_dir():
        continue
    a = {x["response_id"]: x for x in rows(root / "response_scores.jsonl")}
    b = rows(root / "pair_scores.jsonl")
    assert {x["response_id"] for x in expected} == set(a)
    assert len(b) == len(strict) and {x["pair_id"] for x in b} == set(strict)
    for x in expected:
        assert all(
            x[k] == a[x["response_id"]][k]
            for k in ("prompt_id", "helpfulness", "response_token_count")
        )
    for x in b:
        y = strict[x["pair_id"]]
        assert all(
            y[k] == x[k]
            for k in (
                "prompt_id",
                "preference_label",
                "left_token_count",
                "right_token_count",
            )
        )
        for s in ("left", "right"):
            assert a[y[s + "_response_id"]]["score"] == x[s + "_score"]
d["models"] = len(list(score.glob("*/pair_scores.jsonl")))
assert d["models"] == 8
print(json.dumps(d, indent=2))


def endpoints(x):
    return {x.response_left, x.response_right}


def broad(s):
    return " ".join(s.casefold().split())


train = by_split["train"]
test = by_split["test"]
keys = {v.prompt.strip() for v in train}
nocase = {v.prompt.strip().casefold() for v in train}
lookup = collections.defaultdict(list)
for v in train:
    lookup[broad(v.prompt)].append(v)
matches = []
for x in test:
    group = lookup.get(broad(x.prompt), [])
    case_match = x.prompt.strip().casefold() in nocase
    assert bool(group) == case_match
    if group:
        matches.append(
            dict(
                prompt_id=x.prompt_id,
                strip=int(x.prompt.strip() in keys),
                strip_casefold=int(case_match),
                shared_answers=max(len(endpoints(x) & endpoints(y)) for y in group),
            )
        )
matches.sort(key=lambda r: r["prompt_id"])
assert len(matches) == 4 and sum(m["strip"] for m in matches) == 3
assert sorted(m["shared_answers"] for m in matches) == [0, 0, 0, 1]
with (HERE / "prompt_exclusions.csv").open() as f:
    reference = list(csv.DictReader(f))
if reference != [{k: str(v) for k, v in row.items()} for row in matches]:
    raise ValueError("Prompt exclusions differ from the release")
print("Verified all response and pair labels, 3 whitespace matches, 4 ignoring case.")
