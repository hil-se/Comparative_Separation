"""Recalculate the revised analyses from counts, fitted outputs and model scores."""

import os

for var in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OMP_NUM_THREADS",
):
    os.environ[var] = "1"
import argparse
from pathlib import Path

import classification_summary
import helpsteer
import jira
import numpy as np
import pandas as pd
import synthetic

HERE = Path(__file__).resolve().parent


def verify_counts(path):
    with (
        np.load(path, allow_pickle=False) as actual,
        np.load(HERE / "splits.npz", allow_pickle=False) as expected,
    ):
        assert sorted(actual.files) == sorted(expected.files)
        for k in expected.files:
            np.testing.assert_array_equal(actual[k], expected[k], err_msg=k)
    print("All 15 arrays of split counts match.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, help="Write recalculated tables to a new directory"
    )
    parser.add_argument(
        "--counts",
        type=Path,
        help="Verify counts from a new full refit before using them",
    )
    parser.add_argument(
        "--mdn-draws",
        type=Path,
        default=helpsteer.ARCHIVE,
        help="Use an independently regenerated archive of MDN bootstrap refits",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("use standard Python without -O to keep data checks enabled")
    if args.out:
        args.out.mkdir(exist_ok=False, parents=True)
    if args.counts:
        verify_counts(args.counts)
    for producer in (synthetic, classification_summary, jira, helpsteer):
        if producer is classification_summary and args.counts:
            tables = producer.tables(args.counts)
        elif producer is helpsteer:
            tables = producer.tables(args.mdn_draws)
        else:
            tables = producer.tables()
        for name, df in tables.items():
            filename = name + ".csv"
            if args.out:
                df.to_csv(args.out / filename, index=False)
            reference = pd.read_csv(
                HERE / filename,
                keep_default_na=False,
                na_values=[""],
                float_precision="round_trip",
            )
            # Compare very small tail probabilities on their own scale.
            pd.testing.assert_frame_equal(
                df, reference, rtol=1.0e-8, atol=1.0e-11, check_dtype=False
            )
            if "p_perm" in df:
                np.testing.assert_allclose(
                    df["p_perm"], reference["p_perm"], rtol=1.0e-8, atol=0
                )
            print(f"PASS {filename} ({len(df)} rows)")


if __name__ == "__main__":
    main()
