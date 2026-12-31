"""Optional CBLAS backend for the same paired fits as fair_rlhf.mdn."""

import ctypes as ct
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rlhf" / "src"))
from fair_rlhf.mdn import EPOCHS, SEEDS, _initial


@lru_cache(maxsize=1)
def load(path):
    func = ct.CDLL(str(Path(path).resolve())).mdn_scores
    f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    func.argtypes = [ct.c_int] * 6 + [f64, i32, f64, f64, f64, f64]
    func.restype = ct.c_int
    return func


@lru_cache(maxsize=4)
def params(seeds):
    return np.stack(
        [np.concatenate([p.numpy().ravel() for p in _initial(k)]) for k in seeds]
    )


def refit_cpu(path, y, length, scores, w, seeds=SEEDS):
    """Merge copies of each row by frequency. Never pool its score with other scores."""
    counts = np.repeat(np.asarray(w), 2)
    data = np.column_stack([y, length, scores]).astype(float)
    if (
        counts.shape != (len(data),)
        or not len(seeds)
        or not np.isfinite(data).all()
        or not np.issubdtype(counts.dtype, np.integer)
        or counts.min() < 0
        or counts.sum() < 2
    ):
        raise ValueError("Invalid observations, prompt multiplicities or seeds")
    use = counts > 0
    z = data[use]
    p = counts[use] / counts.sum()
    z -= p @ z
    scale = np.sqrt(p @ (z * z))
    if np.any(scale == 0):
        raise ValueError("Constant response or predictor")
    z /= scale
    s = np.ascontiguousarray(z[:, 2:].T)
    initial = params(tuple(seeds))
    func = load(path)
    estimates = []
    for dim in (1, 2):
        # Index conditioning cells in order of first appearance.
        _, unique, inv = np.unique(
            data[use, :dim], axis=0, return_index=True, return_inverse=True
        )
        order = np.argsort(unique)
        cell = np.ascontiguousarray(np.argsort(order)[inv], dtype=np.int32)
        x = np.ascontiguousarray(z[unique[order], :2])
        if dim == 1:
            x[:, 1] = 0.0
        ll = np.empty((len(seeds), len(s)))
        status = func(
            len(x),
            len(z),
            len(s),
            len(seeds),
            initial.shape[1],
            EPOCHS,
            x,
            cell,
            s,
            p,
            initial,
            ll,
        )
        if status:
            raise ArithmeticError(f"mdn_scores failed with code {status}")
        estimates.append(ll)
    return estimates[1] - estimates[0]
