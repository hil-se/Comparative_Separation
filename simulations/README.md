# Synthetic experiments

Run `python revision/reproduce.py` from the repository root to verify
[Tables 2 and 3](../revision/tables2_3.csv) and [Table 4](../revision/table4.csv).
Analytic power uses the quantile for the requested two-sided significance
level. The legacy 1.96 approximation changes a displayed digit for classifier 1
at n=1,000 (0.4743 becomes 0.4744). The original simulation seed is unknown.
A separate multinomial rerun with seed 20261221 is included alongside the
archived frequencies. See [the revision guide](../revision/README.md#synthetic-classifiers).

To repeat the original stochastic sampling programs, run these commands
from the simulations directory.

```sh
python test0.py
python test1.py
python test2.py
python test3.py
```

The four scripts contain the eight cell probabilities for the four classifiers
in the simulation-distribution table. Each evaluates samples of 1,000 and 2,000
observations with twice as many sampled pairs, over 10,000 repetitions, at
alpha = 0.05. Standard output reports the analytic and sampled quantities used
in the simulation tables. Sampling is stochastic; estimates need not match the
paper's final decimal. `simulation.py` implements the tests and sampling.
