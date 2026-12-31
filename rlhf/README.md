# HelpSteer2 reward-model experiment

## Reproduce Table 10 on a CPU

Run these commands from the repository root with Python 3.12.

```sh
python -m pip install -r revision/requirements.txt
python rlhf/reproduce_table.py
python -m unittest discover -s rlhf/tests -v
```

The script verifies all 16 score files against the hashes in `manifest.json`,
recalculates the eight rows and compares them with
[`result/helpsteer2_table.csv`](result/helpsteer2_table.csv).
It writes full-precision values to `rlhf/output/helpsteer2_table.csv`.
The console rounds values as in the paper. The reward models stay fixed.
The CPU script fits 1,600 small auxiliary densities and requires no model download.

## What the columns measure

- `csep_mdn` is the in-sample log gain in nats from adding response length
  to a model of the conditional density of the reward given helpfulness.
  Use all 1,824 responses from 912 prompts. Estimate both densities with
  mixture density networks (MDNs), floor each start's mean gain at zero
  and average across the 100 matched starts.
- `preference_accuracy` is a proportion over all 695 strict preferences.
  A tied model score counts as incorrect.
- `gap_pp` excludes three equal-length pairs. It is 100 times the accuracy
  when the preferred response is longer (416 prompts) minus 100 times the
  accuracy when it is shorter (276 prompts). Each prompt contributes once.
  The CSV includes both numerators and denominators. The signed effect
  size `d` uses these same pairs.
- `p_perm` is the exact two-sided permutation probability for the absolute
  gap, reported separately for each checkpoint without multiplicity adjustment.

## Pointwise comparison

[The reference implementation](src/fair_rlhf/mdn.py) estimates a conditional
mutual information using scores from one fixed checkpoint at a time. It
uses the same responses for fitting and evaluation. It does not tune or
select reward checkpoints. The estimate is sensitive to the fitted
densities, initialization and zero floor. A zero estimate cannot establish
conditional independence.

For each variable, subtract its mean and divide by its population standard
deviation. In one network use rating and a zero input, in the other rating
and token count. Each network has two 32-unit tanh layers and three Gaussian
components. The nine outputs describe three logits for the mixture weights,
three means and three raw scales. The standard deviations are softplus of
the raw scales plus 0.05. PyTorch generates Xavier-uniform weight matrices
of shape 2×32, 32×32 and 32×9 in float32 on the CPU. Biases start at zero.
Fits and scoring use float64. Use the same starting weights for both
networks and all checkpoints within each seed, 1790 through 1889 inclusive.

Train both networks independently on mean negative log likelihood for
100 full-batch epochs without validation or early stopping. Use Adam with
learning rate 0.003, betas 0.9 and 0.999, epsilon 1e-8 and coupled weight
decay 0.001 on all parameters. Score after the last update. For each
initialization, subtract the mean log density with rating alone from the
mean log density with rating and length. The Gaussian normalizing constant
and scale adjustment for the reward cancel. Clip that difference at zero
before averaging. The [resampling guide](../revision/README.md#reconstruct-the-prompt-bootstrap)
describes the prompt intervals and sensitivity results.

## Fixed-count prompt permutation

Assume independent draws from a common population of eligible prompts and
a fixed checkpoint. Under equal directional accuracy, a correct decision has
the same Bernoulli probability in either group. Conditional on the observed
directions and the total number of correct decisions `K`, all placements of
those successes are equally likely. The count `X` correct in the longer group
has a hypergeometric distribution.

For each feasible count `x`, the probability is
`choose(416, x) * choose(276, K - x) / choose(692, K)`. Sum this probability
whenever `abs(692*x - 416*K)` is at least the observed value. This integer
comparison includes ties in both tails. Ordering tables by probability can
give a different two-sided test. The calculation uses no random seed.

The checkpoint evaluator uses this same test in
`cluster_inference.randomization_p_value`. Its repetitions and seed govern
the separate bootstrap interval. If a prompt contributes multiple eligible
pairs, the evaluator reports only the cluster bootstrap interval and returns
a null permutation value. The Table 10 script rejects such input.

## Reproducing the earlier analysis

[Revision ec96f99](https://github.com/hil-se/Comparative_Separation/tree/ec96f99db0d161adeea44b47813727530b343265/rlhf)
reproduces the historical `csep_xfit` field of the original manifest.
Those Gaussian regressions predicted length. The current `csep_mdn` model
predicts reward. The two directions target the same conditional mutual
information in the population but give different fitted estimates. Use
`result/helpsteer2_table.csv` for the current point estimates.


[Revision 0d4aec2](https://github.com/hil-se/Comparative_Separation/tree/0d4aec2f38b0778d106ec3838e3e085f25002d50/rlhf)
contains the original script and CSV. The unchanged source manifest records
its `p_cluster` values from 2,000 independent prompt flips. That procedure
centers the two counts at 346 each, although equal accuracy permits unequal
group frequencies. Table 10 uses `p_perm` from the fixed counts above.

| Checkpoint | Gap (percentage points) | Earlier flips | Fixed counts |
|---|---:|---:|---:|
| Regression FairReweighing | +6.38 | 0.0465 | 0.0532 |
| Comparative q=0.5 | +6.27 | 0.0615 | 0.0750 |

Six of eight individual tests reject at 0.05. The two nonrejections leave
the corresponding gaps uncertain. These tests do not compare checkpoints.

## Data and model lineage

The source dataset is `nvidia/HelpSteer2`, revision
`990b2711a36180dd19d9c94b8627844866f8982a`. Preference records are joined to
pointwise ratings. The prompt-disjoint 80/10/10 split uses seed 1, not the
dataset's official split. Regression training has 14,600 responses from 7,299
prompts; validation and test each have 1,824 responses from 912 prompts.
Helpfulness is on the 0–4 scale; response token count is the sensitive attribute.

All eight models use `meta-llama/Llama-3.1-70B-Instruct`, revision
`1605565b47bb9346c5515c34102e054115b4f98b`, with a scalar reward head and full
fine-tuning. The regression models use MSE (weighted for FairReweighing).
Comparative models use binary Bradley–Terry loss; preference strength is not
multiplied into that loss.

| Rows | Training data | Saved-model protocol |
|---|---|---|
| Regression ± FairReweighing | 14,600 responses | 200 optimizer steps, global batch 128 |
| Comparative All (Natural) | 5,705 non-tied pairs | One epoch, validation-selected step 89, global batch 64 |
| Comparative q=0, .25, .5, .75, 1 | 2,324 sampled pairs per arm | Historical 200-step checkpoints, global batch 64 |

The eight rows use the original checkpoints and training budgets.
`manifest.json` records score hashes, checkpoint identities and test artifact
hashes. `provenance/` retains the data audits. The training configurations
preserve the historical 200-step composition setting.

## Rebuild data and train (GPU)

The training source is included under `scripts/` and `src/`. Dataset
normalization comes from FairRLHF commit `e64eb0e`. The evaluator and
training helpers come from the source revision in `manifest.json`, with the
fixed-count test and MDN comparison described above.
These scripts require access to the gated Llama model and a configured
distributed GPU environment. No checkpoints or access credentials are included.

From `rlhf/`, after installing the root requirements:

```sh
export PYTHONPATH="$PWD/src"
python scripts/audit_helpsteer2.py \
  --revision 990b2711a36180dd19d9c94b8627844866f8982a \
  --tokenizer meta-llama/Llama-3.1-70B-Instruct \
  --tokenizer-revision 1605565b47bb9346c5515c34102e054115b4f98b \
  --seed 1 --pairs-output data/processed/phase1_pairs/pairs.jsonl
python scripts/prepare_helpsteer2_regression.py
python scripts/prepare_helpsteer2_bt.py
```

Authenticate with Hugging Face and cache the pinned model before training
(the regression configuration uses `local_only`). Use the distributed launcher
appropriate to your cluster; for a single machine with 16 GPUs, for example:

```sh
torchrun --standalone --nproc_per_node=16 scripts/train_phase2_bt.py \
  --config configs/phase2_helpsteer2_bt_llama31_long_050.toml
```

For the other composition arms change `050` to `000`, `025`, `075`, or `100`.
Use `phase2_helpsteer2_bt_llama31_natural_top3.toml` for Natural. For regression,
use `train_phase2_regression.py` and the corresponding regression config.
Multi-node runs need the launcher's node count, ranks, rendezvous, and network
settings; `expected_world_size` is 16. Output paths are relative to this directory.

FSDP checkpoints need HF export before scoring. For a selected checkpoint:

```sh
python scripts/consolidate_phase2_fsdp.py \
  --checkpoint artifacts/checkpoints/RUN/checkpoint-STEP \
  --output-dir artifacts/checkpoints/RUN_hf --expected-numel 69503041536
python scripts/evaluate_phase2_regression.py \
  --checkpoint artifacts/checkpoints/RUN_hf \
  --data-root data/processed/phase2_helpsteer2_regression \
  --output-dir output/RUN --seed 1234 --bootstrap-repetitions 2000
```

Replace `RUN` and `STEP` with the trained model and selected step. Full refitting
is stochastic and hardware/library dependent. The CPU command above is the
direct route for reproducing Table 10 from the archived predictions.
