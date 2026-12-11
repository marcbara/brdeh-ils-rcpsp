# Alternative designs of the ILS (Supplementary Section S14, Table S26)

After V7 (V7sb) was fixed, 24 alternative designs of its iterated local search were
tested, each as an independent switch over V7sb with everything else unchanged
(same start, seeds, parameters and counting rule).

- Code: `experiments/ils_alternatives.jl` (switches) and `experiments/alternatives_driver.jl`
  (driver). Arm `B` is V7sb run through the same code path.
- Instances: the development instances of the ILS, `_1` and `_2` of J60 and J120
  (`dev_instances.txt`, 216 instances), seeds 21-30, 50,000 counted schedules.
- The configurations and the analysis of each round were fixed in writing before the
  round was run. Inclusion criterion: mean gap on J120 at 50,000 schedules below that of
  `B` with a paired Wilcoxon test at p < 0.05 (unadjusted, exploratory), without a
  significant loss on J60 at 50,000 schedules. No alternative met it.

## Rounds

| Round | Arms | Runs |
|---|---|---|
| 1 | B, W, SP, H, D, SA, V, VH, V10 | 19,440 |
| 2 | round 1 again, plus Wlo, Whi, SP5, SP20, Hall, Dle, SA01, SA05, Vnr, V20 | 41,040 |
| 3 | B, DA, Vbi | 6,480 |
| 4 | B, T, TL, VN, VN+T | 10,800 |

Total 77,760 runs. Round 2 reproduced every run of round 1, and the `B` runs of rounds
3 and 4 are identical to those of round 2. Table S26 uses rounds 2-4.

## Arms

| Arm | Design |
|---|---|
| W, Wlo, Whi | window size drawn per perturbation in 5-20%, 2-10%, 10-30% of the activities |
| SP, SP5, SP20 | list split into 10, 5, 20 contiguous blocks, rebuilt in cyclic order |
| H, Hall | memory keyed by the set of window activities; reuse the best known order with probability 0.5 / always |
| D, Dle | demon acceptance: accept an increase d of the base makespan if d < credit / d <= credit |
| DA | demon in which moves of equal makespan spend the credit |
| SA01, SA05, SA | simulated annealing; initial temperature such that a loss of 0.1%, 0.5%, 1% of the base makespan is accepted with probability 0.5, decreasing linearly to zero |
| V, Vnr, VH, V10, V20, Vbi | VNS over block sizes: n = 5..1 blocks (n = 1 is a full rebuild); n = 5..2 without the full rebuild; V with a memory per level; n = 10..1; n = 20..2; V with best improvement and random block order |
| T, TL | secondary criterion f2 of Paraskevopoulos et al. (2016) for moves of equal makespan, in the acceptance / in the acceptance and the local search |
| VN, VN+T | VNS over move types: random feasible insertions, then the window rebuild of V7; VN with f2 |

## Files

- `data/roundK/runs.csv.gz`, `traj.csv.gz`: one row per run (with per-move diagnostics in
  the `moves` column) and the improvement trajectories; `summary.csv` and `analysis.txt`:
  output of `analyse_dev.py`.
- `analyse_dev.py`: mean gaps, paired differences against `B`, bootstrap intervals,
  Wilcoxon tests and the inclusion rule.
  `python analysis/alternatives/analyse_dev.py analysis/alternatives/data/round2`
- `analyse_diag.py`: mechanism diagnostics (records per 1,000 schedules by move class,
  share of the budget off the best solution, memory hit rates).
- `make_table_s26.py`, `alt_results.json`: the values of Table S26.
- `modal_dev.py`: the cloud launcher used to run the rounds. Makespans are
  deterministic; the cloud CPU times are not used anywhere.

The experiment files were renamed for publication (identifiers and comments only). The
renamed code reproduced all columns of 100 archived runs exactly (2 instances x 2 seeds
x 25 arms), and `make_table_s26.py` reproduces `alt_results.json` exactly.
