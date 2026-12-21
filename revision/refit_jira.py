"""Refit Jira heads with the saved features, or optionally regenerate MiniLM features."""

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from jira import read_inputs, weights

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path, help="A new directory for both training runs")
parser.add_argument(
    "--encode",
    action="store_true",
    help="Download the pinned encoder and fit on regenerated features",
)
args = parser.parse_args()
out = args.output
out.mkdir(exist_ok=False, parents=True)
d, manifest, frame = read_inputs()
x, y, test = d["x"], d["y"], d["test"]
w = weights(d["a"][~test], y[~test]).astype(np.float32)
target = d
if args.encode:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        manifest["encoder"], revision=manifest["encoder_revision"], device="cpu"
    )
    assert model.max_seq_length == manifest["max_sequence_length"]
    text = [s.strip() for s in frame.text]
    token_ids = model.tokenizer(text, truncation=False, padding=False)["input_ids"]
    np.testing.assert_array_equal([len(t) for t in token_ids], d["untruncated_tokens"])
    fresh = model.encode(text, batch_size=32, show_progress_bar=True)
    np.save(out / "embeddings.npy", fresh)
    print("Max absolute embedding change", abs(fresh - x).max())
    x = fresh
options = tf.data.Options()
options.threading.private_threadpool_size = 2
res = dict(
    tensorflow=tf.__version__,
    keras=tf.keras.__version__,
    encoder_regenerated=args.encode,
)
print(res)
for name in ["baseline", "fairreweighing"]:
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(0)
    model = tf.keras.Sequential(
        [tf.keras.layers.Input((x.shape[1],)), tf.keras.layers.Dense(1)]
    )
    model.compile(optimizer="adam", loss="mae", metrics=["mae"])
    weights = w if name == "fairreweighing" else np.ones(sum(~test), dtype=np.float32)
    train = (
        tf.data.Dataset.from_tensor_slices((x[~test], y[~test], weights))
        .shuffle(int(sum(~test)), seed=0)
        .batch(32)
        .with_options(options)
    )
    val = (
        tf.data.Dataset.from_tensor_slices((x[test], y[test]))
        .batch(32)
        .with_options(options)
    )
    path = out / (name + ".keras")
    hist = model.fit(
        train,
        validation_data=val,
        epochs=600,
        verbose=0,
        callbacks=[
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="loss", patience=100, factor=0.3, min_lr=1e-6
            ),
            tf.keras.callbacks.ModelCheckpoint(
                path, monitor="loss", save_best_only=True
            ),
        ],
    )
    rebuilt = tf.keras.models.load_model(path)(x[test], training=False).numpy().ravel()
    np.save(out / (name + ".npy"), rebuilt)
    share = np.where(y[test, None] > y[test][None, :])

    def pred(v):
        return v[share[0]] > v[share[1]]

    res[name] = dict(
        best_epoch=int(1 + np.argmin(hist.history["loss"])),
        MAE=float(np.mean(abs(rebuilt - y[test]))),
        max_abs_change=float(np.max(abs(rebuilt - target[name]))),
        changed_orders=int(np.sum(pred(rebuilt) != pred(target[name]))),
    )
    print(name, res[name], flush=True)
(out / "results.json").write_text(json.dumps(res, indent=2))
