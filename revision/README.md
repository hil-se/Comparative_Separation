# Reproducing the revised analyses

Run all commands from the repository root. Use Python 3.12 with the
[analysis requirements](requirements.txt) in an isolated environment. The
[quick start](../README.md) installs the five packages. The default checks
use PyTorch on the CPU and need no network or GPU.

```sh
python revision/reproduce.py --out reproduced
```

The script compares twelve result files with their committed values and optionally
writes the recalculations to a **new** directory. Omitting `--out` checks in
memory. Use standard Python with assertions enabled. Floating-point comparisons
allow small rounding differences. The prompt tests compare even the smallest
tail probabilities with zero absolute tolerance. All resampling analyses hold
task models fixed. For HelpSteer2 the default run refits the auxiliary
densities for the point estimates and uses the archived bootstrap estimates
for the intervals. It may take several minutes on a CPU.

## Synthetic classifiers

[Tables 2 and 3](tables2_3.csv) include the eight generating probabilities
in the order of `r1` through `r8` in each [simulation program](../simulations/)
and the four signed contrasts. [Table 4](table4.csv) reports the probability
of rejecting at least one of two tests at 0.05 per contrast. The power
calculation uses the full two-sided normal quantile. For classifier 1 and
1,000 pointwise observations the result is 0.4743555964, or 0.4744 to four
places.

`archived_simulation` transcribes the original 10,000 repetitions. Their
initial random state was unavailable. `seeded_check` independently draws
10,000 multinomial count tables per setting with NumPy's default generator,
seed 20261221. For pairs, both endpoints are independent population draws.
The ninth outcome absorbs reference ties. Prediction ties count as misses.
The last four columns compare the first rate and its variance at the expected
cell size with the simulated mean and sample variance. The classifier 0 rows
correspond to the moment examples in the paper.

## Classification

[Table 6](table6.csv) uses 1,000 splits per dataset and treatment. `None`
denotes unit weights. The four designs in [splits.npz](splits.npz) have the
following order.

| Code | Attempt budget | Decision |
|---|---|---|
| P | All test instances | Either two-sided pointwise Wald test rejects |
| R | 2n pairs with replacement | Either two-sided pairwise Wald test rejects |
| D | floor(n/2) disjoint attempts | Either exact contrast rejects |
| H | First floor(n/2) attempts from R | Either exact contrast rejects |

Each count array has shape (1000, 4, 4, 2) for split, design, cell and
(total, correct). P uses positive outcomes by A=1,0 then negative outcomes
by A=1,0. The pair cells follow 10, 01, 11, 00 with the positive outcome
first. Equal outcomes are discarded. The two matched-budget frequencies
use only splits with all cells populated in **both** H and D. `usable_both`
gives their denominator. A prediction tie is incorrect on a strict pair.

The observed P and R decisions use 0.05 per contrast. `agreement_PR` includes
joint nonrejections. The expected columns substitute mean conditional rates
from the opposite half of the runs. `conditional_R` uses each held-out pool's
own rates. The latter concerns repeated pair draws from that pool. Reusing
the same records across splits precludes interpreting splits as independent
population samples. The archive columns retain the earlier frequencies and
the changes are current minus archived. Twenty of 24 differ, by up to 0.051.
The earlier aggregates cannot identify the cause.

[Sparse cells](sparse_cells.csv) counts splits with any cell having fewer
than five successes or fewer than five failures, and with any zero among
these counts. The P and R exact tests condition on both cell sizes and the
total correct within each contrast. They sum the hypergeometric tails for
absolute rate differences at least as large as observed, assuming exchangeable
correctness under equality. They use the same full samples as the Wald tests.

German Credit `a9` equals 1 for A91, A93 or A94 (690 records) and 0 for A92
(310). See [Grömping, section 4.2](https://www1.beuth-hochschule.de/FB_II/reports/Report-2019-004.pdf#page=7)
and the [corrected UCI description](https://archive.ics.uci.edu/dataset/573/south+german+credit+update).
The historical `german-sex` and `german_*_sex` names identify this code
partition. Those groups mix sex and marital status. We do not infer anyone's
sex. [Age sensitivity](german_age.csv) removes A9 from the fitted inputs and
group weights, preserving the original joint stratification and pair draws.

To reproduce the count file, run these optional commands in the pinned
environment with one math-library thread. The first runs 6,000 primary and
3,000 sensitivity fits. The second compares every count before checking the
tables. A different platform, estimator or math library can change a boundary
prediction or the random stream.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python revision/classification_counts.py rerun/splits.npz
python revision/reproduce.py --counts rerun/splits.npz
```

Seed 0 drives the original joint splits, estimators and replacement draws.
A separate generator seeded 20261221 supplies the disjoint matchings.
The [classification guide](../classification/) describes the original
slow reference implementation.

## Jira

[Table 9](table9.csv) uses a separate seed-0 refit on 219 non-test issues.
The [manifest](jira_manifest.json) records hashes, encoder revision and
original training versions. [jira.npz](jira.npz) stores 284 embeddings,
untruncated token counts, labels, groups, test indicator, test row indices,
training weights, two affine layers and both sets of 65 held-out predictions.
The script verifies the dataset hash, weights, indices and layer outputs.
The frozen all-MiniLM-L6-v2 encoder receives the title and available
description in `text`. Fifty records lack a description. The 256-token
limit truncates 48 inputs, including 16 test issues.

The normalized logistic log gain is fitted and evaluated on the 65 test
issues. For unequal targets, orient the 1,703 pairs with the larger target
first. The cross gap is accuracy in 10 minus 01, the within gap 11 minus 00.
Differences are percentage points. The paired change subtracts unit weights
from FairReweighing. In each of 10,000 draws, resample issues with replacement
using seed 20261221, preserving both predictions. Multiply the endpoint
multiplicities to reconstruct the pairs. Intervals are percentile limits at
2.5% and 97.5% conditional on the two fits.

To refit from the stored embeddings in a separate environment, install the
analysis requirements and TensorFlow. A CPU replay was tested with TensorFlow
2.19.1 and Keras 3.13.2. For the original software versions see the manifest.

```sh
python revision/refit_jira.py rerun/jira
```

The optional `--encode` flag also requires sentence-transformers and downloads
the pinned encoder. It checks token counts and fits on the regenerated
embeddings. The script reports prediction differences and changed orderings.
Refits may vary across software or hardware.

## HelpSteer2

[Table 10](../rlhf/result/helpsteer2_table.csv) is regenerated by
`python rlhf/reproduce_table.py`. See the [reward-model guide](../rlhf/)
for training and the exact test. The revision checks all 16 saved score
hashes and the eight model mappings. The following checks keep the original
checkpoints and preferred-length definitions.

* [Prompt exclusions](prompt_exclusions.csv) lists four already published
  test prompt identifiers, their matching rules and exact shared answer
  counts. Exact IDs preserve case and surrounding whitespace after line
  ending normalization. Three test prompts match training prompts after
  trimming. Ignoring case adds one. Collapsing internal whitespace adds no
  further test matches. One of the four shares one answer with a matching
  training prompt. These are exploratory exclusions.
* [Model results](table10_checks.csv) give all eight checkpoints for the
  original IDs and both exclusion rules. The primary accuracy uses all 695
  strict preferences. The gap and test use the 692 unequal-length cases.
  The direction is longer preferred minus shorter preferred. Tied predictions
  count as misses. Each exact probability tests a single checkpoint without
  adjustment across checkpoints.
* [Leave-one-out results](leave_one_out.csv) enumerate the four distinct
  deletion types per model. Multiplicities sum to 692 per model.
* [Reference labels](reference_labels.csv) compare direct preferences with
  the strict rating order on the same 582 eligible pairs. The 692 pairs
  contain 573 agreements, 110 rating ties and nine reversals.
* [Signed gains](mdn_starts.csv) report the full-minus-restricted mean
  log score for each prompt rule, initialization and checkpoint. `clipped`
  is the maximum of this value and zero. [Model results](table10_checks.csv)
  give their mean after clipping (`csep_mdn`), their signed mean, how many
  were negative and the clipped value for seed 1790.
* [Initialization sensitivity](mdn_sensitivity.csv) gives the smallest and
  largest Spearman correlations across individual starts, plus the
  correlation with the mean signed gain. These ranges describe numerical
  sensitivity. [Rank intervals](rank_intervals.csv) quantify sampling
  variation across prompts, conditional on the checkpoints and starts.

### Reconstruct the prompt bootstrap

The [pointwise method](../rlhf/README.md#pointwise-comparison) uses two
in-sample MDNs for each checkpoint and start. For the main estimate
(`mdn_mean_100`), average the 100 zero-floored gains **before** ranking
checkpoints. We also report the first start alone (`mdn_seed_1790`). The
six-checkpoint Spearman coefficient varied substantially across starts
(0.257 to 0.943), so the analysis reports the average and the original
single-start check. We retain every start regardless of its correlation.

1. Align responses by prompt ID, then token count and response ID. For each
   rule restart NumPy PCG64 at seed 20261221. Draw prompt multiplicities
   from a uniform multinomial on the retained prompts with sample size
   equal to their count (912, 909 or 908). Both responses and any eligible
   preference travel together across all eight checkpoints.
2. Recompute the two directional accuracies, the pooled within-direction
   standard deviation and the signed standardized difference `d`. For every
   score column, restandardize all variables and refit both MDNs on the
   resampled rows for 100 epochs with the same starting weights as before.
3. Across checkpoints, compute Pearson and Spearman correlations between
   `abs(d)` and the estimated information gain. Repeat after omitting q=0 and
   q=1. Use average ranks for ties. Report the 2.5th and 97.5th percentiles
   of Spearman's coefficient as `lo` and `hi`. The primary panel uses 10,000
   draws, with 2,000 per exclusion rule. The first-start analysis uses
   10,000 draws per rule, sharing the corresponding draws with the panel.

[mdn_draws.npz](mdn_draws.npz) contains checkpoint IDs, initialization seeds
and, per rule, the draw-by-checkpoint matrices `_mean` and `_first` plus a
SHA-256 digest (`_sha256`) of the full 10,000×912 prompt multiplicity matrix
in row-major, little-endian int32 format. Excluded prompts have count zero.
The default check regenerates that matrix, verifies the digest and column
order, and recomputes the paired effects and correlations. It never reads
a saved correlation as an input.

The PyTorch implementation can check a single draw directly from the
archived responses. The draw range is zero-based with an exclusive stop.
A single panel draw refits 1,600 networks. The CPU reference can take a
few minutes for one draw. For a CUDA device with float64 support, add
`--device cuda` and choose an initialization `--batch-size` that fits in memory.

```sh
python revision/mdn_bootstrap.py --rule original --start 0 --stop 1
```

A full reconstruction refits more than 22 million networks. An optional
[CBLAS implementation](mdn_cpu.cpp) sums analytic likelihood gradients for
identical conditioning inputs and uses frequency weights for repeated rows.
It keeps every score in the likelihood. Use a C++17 compiler, single-threaded
BLAS and one or more draw workers. Build one of the following libraries locally.

```sh
# macOS with Accelerate
clang++ -O3 -std=c++17 -fPIC -shared -framework Accelerate revision/mdn_cpu.cpp -o mdn_cpu.dylib
export MDN_CPU_LIBRARY="$PWD/mdn_cpu.dylib"
export VECLIB_MAXIMUM_THREADS=1

# Linux with CBLAS and OpenBLAS development headers
g++ -O3 -std=c++17 -fPIC -shared revision/mdn_cpu.cpp -o mdn_cpu.so -lopenblas
export MDN_CPU_LIBRARY="$PWD/mdn_cpu.so"
export OPENBLAS_NUM_THREADS=1
```

The unit tests compare the optional library with expanded PyTorch fits
when `MDN_CPU_LIBRARY` is set. To regenerate **without reading** the
archived estimates, cache all fits and assemble a new archive. The run
resumes at missing draws and can take many hours. Use a fresh cache when
changing the data or algorithm. Omit `--library` and `--jobs` to use PyTorch.

```sh
python -m unittest discover -s revision -v
python revision/mdn_bootstrap.py --library "$MDN_CPU_LIBRARY" --jobs 8 --stop 10000 --cache rerun/mdn --no-check
python revision/mdn_bootstrap.py --cache rerun/mdn --pack rerun/mdn/new_draws.npz
python revision/reproduce.py --mdn-draws rerun/mdn/new_draws.npz
```

Dropping `--no-check` also verifies each draw against the released estimates
at absolute tolerance 1e-8 nats. A fresh archive requires a new filename.
Checkpoints, reward scores and test assignments remain unchanged throughout.

### Check prompt IDs against the upstream data

Optional public-data verification downloads the three compressed archives
from [the pinned HelpSteer2 revision](https://huggingface.co/datasets/nvidia/HelpSteer2/tree/990b2711a36180dd19d9c94b8627844866f8982a).
It checks the SHA-256 digests, alignment, split assignments, labels, test
pair hash and exclusion list using the released token counts. No tokenizer
or private model access is needed. Omit `--download` to read an existing
directory containing train.jsonl.gz, validation.jsonl.gz and preference.jsonl.gz.

```sh
python revision/verify_prompts.py rerun/hs2 --download
```
