# Comparative Separation

Replication package for *Comparative Separation: Evaluating Separation on
Comparative Judgment Test Data*.

## Reproduce the revised analyses

From the repository root, use Python 3.12 and a fresh environment.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r revision/requirements.txt
python revision/reproduce.py
python -m unittest discover -s revision -v
python -m unittest discover -s rlhf/tests -v
```

The checks run on a CPU using the included data, split counts, fitted outputs and
scores. The HelpSteer2 check fits the two auxiliary mixture density networks
(MDNs) for 100 matched starts on each of eight fixed checkpoints. Allow several
minutes for the point estimates. It rebuilds the rank intervals from
[archived prompt refits](revision/mdn_draws.npz).
The [revision guide](revision/README.md) explains the assumptions, seeds,
output columns, optional refits and checks against the public data.

| Analysis | Current results | Inputs and procedures |
|---|---|---|
| Synthetic classifiers | [Tables 2–3](revision/tables2_3.csv) and [Table 4](revision/table4.csv) | [Simulation programs](simulations/) |
| COMPAS and German Credit | [Table 6](revision/table6.csv), [sparse cells](revision/sparse_cells.csv) and [age sensitivity](revision/german_age.csv) | [Classification](classification/) |
| Jira | [Table 9](revision/table9.csv) | [Stored refit](revision/jira_manifest.json) and [issue data](regression/) |
| HelpSteer2 | [Table 10](rlhf/result/helpsteer2_table.csv), [prompt exclusions](revision/table10_checks.csv) and [rank intervals](revision/rank_intervals.csv) | [Checkpoint scores and procedures](rlhf/) |

German Credit A9 combines personal status and sex. Its indicator compares
A91/A93/A94 with A92. It cannot identify a sex disparity. Historical
`german-sex` and `german_*_sex` fields denote this same partition. COMPAS
uses a separate sex field.

The [MDN procedure](revision/README.md#reconstruct-the-prompt-bootstrap)
can also refit individual draws or regenerate all intervals from the scores.
The [signed gains](revision/mdn_starts.csv) and
[initialization checks](revision/mdn_sensitivity.csv) distinguish variation
across starting weights from variation across prompts.

## Earlier versions

The [previous Table 10](https://github.com/hil-se/Comparative_Separation/tree/ec96f99db0d161adeea44b47813727530b343265/rlhf)
used ten-fold Gaussian fits for response length. The current column uses
in-sample MDNs for reward scores. The checkpoints, preferred-length groups
and fixed-count tests are unchanged.


[The original package](https://github.com/hil-se/Comparative_Separation/tree/0d4aec2f38b0778d106ec3838e3e085f25002d50)
preserves the earlier analyses. [The fixed-count Table 10 update](https://github.com/hil-se/Comparative_Separation/tree/1263439cfd93852d5c4943001e25d2bb64324568/rlhf)
introduced `p_perm`. Earlier `p_cluster` fields used a different test. The
`classification/result/` and `regression/result/` files preserve historical
aggregates. The compatibility directory `real/` and root `cp.py` remain for
older links. Use the revision guide for the current manuscript.

For the original program entry points, install the relevant training packages
from the root `requirements.txt` in a separate environment. The working
directories below matter.

```sh
(cd classification/src && python classification.py)
(cd regression/src && python regression.py)
python rlhf/reproduce_table.py
```

The classification command runs the primary design with the new A9 name.
The regression command runs the earlier stochastic protocol with sampled pairs.
The last command rebuilds the current Table 10 directly from archived scores.
