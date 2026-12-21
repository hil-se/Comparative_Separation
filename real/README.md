# Compatibility copy

This directory retains the earlier datasets and aggregate outputs.
The programs under `src/` write directly to `result/`. To keep the archived
files intact, use [the current replication instructions](../revision/) or the
separate [classification](../classification/) and [regression](../regression/)
entry points.

The archived `german-sex` column corresponds to A91/A93/A94 versus A92.
This combined personal-status code cannot be interpreted as a sex group.
The loader now names the unchanged indicator `a9`. COMPAS retains its
separate sex field. See the [corrected codebook](https://archive.ics.uci.edu/dataset/573/south+german+credit+update).
