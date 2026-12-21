# COMPAS and German Credit

[Current Table 6](../revision/table6.csv) combines rejection frequencies,
power benchmarks and decision agreement from the same fits. See the
[revision guide](../revision/README.md#classification) for the 9,000 fits,
split counts, sparse-cell checks and sensitivity to retaining A9.
`result/classification.csv` preserves earlier aggregate frequencies. The
archive and the current rerun differ in 20 of 24 entries by up to 0.051.

Run the original primary design from the repository root with the
[analysis requirements](../revision/requirements.txt).

```sh
(cd classification/src && python classification.py)
```

The new file is `classification/output/classification.csv`. The script
uses NumPy seed 0, 1,000 splits per dataset and treatment, logistic
regression, and unit weights, FairBalance or Reweighing. `exp.py` splits
within joint group and label strata. `preprocessor.py` implements the
weights. `metrics.py` tests two contrasts at 0.05 per contrast.

For German Credit, `german-a9` compares A91, A93 and A94 (690) with A92
(310). Historical `german-sex` and `german_*_sex` names refer to this
partition. A9 mixes personal status and sex. It cannot identify a sex gap.
We retain the same data and split strata. See the
[original file](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)
and the [corrected codebook](https://archive.ics.uci.edu/dataset/573/south+german+credit+update).
[COMPAS](https://github.com/propublica/compas-analysis) retains its sex
indicator and the original two-category race grouping.
