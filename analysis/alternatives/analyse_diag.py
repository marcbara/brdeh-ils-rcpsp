"""Mechanism diagnostics of a development round of the alternative ILS designs.

  python analysis/alternatives/analyse_diag.py analysis/alternatives/data/round2 [j120|j60]

Per arm: ILS moves, share of the ILS budget off the best solution, hashmap hit rates,
demon credit; and per move class (window size, block, hash/rebuild, VNS level):
share of the ILS schedules, improvement rate of the base per move, and new global
records per 1 000 schedules.
"""
import csv, gzip, sys
from collections import defaultdict
from pathlib import Path

base = Path(sys.argv[1])
st = sys.argv[2] if len(sys.argv) > 2 else "j120"
A = defaultdict(lambda: defaultdict(float)); M = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))
N = defaultdict(int); arms = []
for r in csv.DictReader(open(base / "runs.csv") if (base / "runs.csv").exists() else gzip.open(base / "runs.csv.gz", "rt")):
    if not r["instance"].startswith(st + "/"):
        continue
    a = r["arm"]; N[a] += 1
    if a not in arms: arms.append(a)
    for c in ("ils_iters", "ils_accepted", "ils_records", "worse_accepted", "hash_reuses", "hash_key_known",
              "hash_same", "demon_credit", "sched_off_best", "resets"):
        A[a][c] += float(r[c])
    A[a]["ils_sched"] += 50000 - float(r["ils_start"]) if float(r["ils_start"]) >= 0 else 0
    for item in filter(None, r["moves"].split(";")):
        cls, *v = item.split(":")
        for i, x in enumerate(map(int, v)):
            M[a][cls][i] += x

print(f"== {st.upper()}: per run means")
print(f"{'arm':<6}{'moves':>7}{'acc':>6}{'impr%':>7}{'rec':>6}{'off-best%':>10}{'worse':>7}{'hkey%':>7}{'hreuse':>7}{'credit':>7}")
for a in arms:
    n = N[a]; m = A[a]
    impr = sum(v[1] for v in M[a].values()); mv = sum(v[0] for v in M[a].values())
    print(f"{a:<6}{m['ils_iters']/n:7.0f}{m['ils_accepted']/n:6.0f}{100*impr/max(mv,1):7.2f}{m['ils_records']/n:6.2f}"
          f"{100*m['sched_off_best']/max(m['ils_sched'],1):10.1f}{m['worse_accepted']/n:7.1f}"
          f"{100*m['hash_key_known']/max(m['ils_iters'],1):7.1f}{m['hash_reuses']/n:7.1f}{m['demon_credit']/n:7.1f}")

print(f"\n== {st.upper()}: per move class (share of ILS schedules, base improvements per 100 moves, records per 1000 schedules)")
for a in arms:
    tot = sum(v[3] for v in M[a].values())
    parts = []
    for cls in sorted(M[a]):
        mv, im, rc, sc = M[a][cls]
        parts.append(f"{cls}: {100*sc/max(tot,1):.0f}% sch, {100*im/max(mv,1):.2f} impr/100, {1000*rc/max(sc,1):.3f} rec/1k")
    print(f"{a}:\n   " + "\n   ".join(parts))
