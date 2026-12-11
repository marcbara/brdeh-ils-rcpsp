# Paired timing campaign (Table 4, Supplementary Section S10, Tables S17-S18)

V0, V5, V6 and V7 (V7sb) at 50,000 counted schedules on every instance of J30, J60 and
J120 with seeds 1-10: 62,400 runs on one dedicated machine (Intel Core i9-10940X,
14 physical cores, Windows), with Julia 1.11.9 and the `Manifest.toml` of this
repository.

- Driver: `experiments/timing_campaign.jl`. The four runs of a block (instance, seed)
  run consecutively in a random order, and the blocks are shuffled within each worker.
  Timing contract as in the 50,000-schedule experiment: the CPU time of the process
  and the monotonic wall-clock time include reading the instance, the initialization
  and the search; a symmetric warm-up and the verification decodings are excluded.
- Twelve single-threaded workers (`--threads=1 --gcthreads=1`), each pinned to a
  different physical core (`shard.cmd`, `launch.cmd`); instances split by `(i-1) % 12`.
- Every run reproduced the makespan at 50,000 schedules and the counters of the
  corresponding archived run (`data/final50k` for V0/V5/V6, `analysis/v7/data` for
  V7sb), and its schedule was checked for precedence, resources and makespan.
- The protocol and the analysis were fixed before the campaign was started.

## Files

- `data/timing_runs.csv.gz`: one row per run (`worker` = shard).
- `tables.py`: the numbers of Table 4 and Tables S17-S18 (`paper_numbers.json`):
  mean CPU and wall time per run, and the instance-weighted geometric mean of the paired
  ratio with a percentile bootstrap interval over instances (20,000 resamples, seed
  20261210). `analyse.py` prints the same summary (`analysis.txt`, `ratios.json`).

Run from this directory: `python tables.py`.
