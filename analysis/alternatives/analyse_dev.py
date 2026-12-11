"""Analysis of one development round of the alternative ILS designs (README.md).

  python analysis/alternatives/analyse_dev.py analysis/alternatives/data/round2

Gap as in analysis/v7/analyse_v7.js: per instance, 100 * (mean over seeds of the best
makespan within the budget - CPM lower bound) / CPM lower bound (J60/J120).
Contrast arm - B per instance; paired Wilcoxon signed-rank with the normal
approximation and zeros dropped (same as analyse_v7.js), percentile bootstrap CI.
Inclusion rule (fixed before the run): mean gap on J120 at 50 000 below B with
p < 0.05, and no significant worsening on J60 at 50 000.
"""
import csv, gzip, math, random, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def _open(p):
    """Read <p> or, if absent, <p>.gz."""
    p = Path(p)
    return open(p) if p.exists() else gzip.open(str(p) + ".gz", "rt")
BUDGETS = (1000, 5000, 25000, 50000)

def cpm(inst):
    L = (ROOT / "solvers/br-deh/inputs" / inst).read_text().splitlines()
    n = int(L[5].split()[-1])
    succ = [[int(x) - 1 for x in L[18 + i].split()[3:]] for i in range(n)]
    dur = [int(L[18 + n + 4 + i].split()[2]) for i in range(n)]
    es = [0] * n
    for i in range(n):
        for j in succ[i]:
            es[j] = max(es[j], es[i] + dur[i])
    return max(e + d for e, d in zip(es, dur))

def wilcoxon(d):
    z = sorted(((abs(x), 1 if x > 0 else -1) for x in d if x != 0), key=lambda t: t[0])
    n = len(z)
    if not n: return 1.0
    rk = [0.0] * n; i = 0
    while i < n:
        j = i
        while j + 1 < n and z[j + 1][0] == z[i][0]: j += 1
        for k in range(i, j + 1): rk[k] = (i + j) / 2 + 1
        i = j + 1
    wp = sum(r for r, (_, s) in zip(rk, z) if s > 0)
    mu = n * (n + 1) / 4; sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    return math.erfc(abs((wp - mu) / sd) / math.sqrt(2))

def boot(d, reps=10000):
    rnd = random.Random(12345); m = len(d)
    ms = sorted(sum(d[rnd.randrange(m)] for _ in range(m)) / m for _ in range(reps))
    return ms[int(0.025 * reps)], ms[int(0.975 * reps)]

def main(folder):
    base = Path(folder)
    traj = defaultdict(list); arms = []; feas = 0; nruns = 0
    for r in csv.DictReader(_open(base / "runs.csv")):
        nruns += 1; feas += r["feasible"] == "true"
        if r["arm"] not in arms: arms.append(r["arm"])
    assert feas == nruns, f"{nruns - feas} infeasible runs"
    for r in csv.DictReader(_open(base / "traj.csv")):
        traj[(r["instance"], r["seed_idx"], r["arm"])].append((int(r["schedules"]), int(r["makespan"])))
    insts = sorted({k[0] for k in traj}); seeds = sorted({k[1] for k in traj}, key=int)
    for i in insts:
        for s in seeds:
            for a in arms:
                assert (i, s, a) in traj, f"missing {i} {s} {a}"
    ref = {i: cpm(i) for i in insts}
    at = lambda t, B: min(m for sc, m in t if sc <= B)
    gap = {}
    for a in arms:
        for B in BUDGETS:
            for i in insts:
                v = [at(traj[(i, s, a)], B) for s in seeds]
                gap[(a, B, i)] = 100 * (sum(v) / len(v) - ref[i]) / ref[i]
    print(f"{nruns} runs, all feasible; {len(insts)} instances, seeds {seeds[0]}-{seeds[-1]}, arms {arms}\n")
    out = ["set,budget,arm,mean_gap,diff_vs_B,ci_lo,ci_hi,wins,ties,losses,p"]
    for st in ("j60", "j120"):
        I = [i for i in insts if i.startswith(st + "/")]
        print(f"== {st.upper()} ({len(I)} instances): mean gap, and difference vs B [95% CI] p (W/T/L)")
        for B in BUDGETS:
            gB = sum(gap[("B", B, i)] for i in I) / len(I)
            print(f"  {B:>6}  B {gB:.3f}")
            for a in arms:
                if a == "B": continue
                d = [gap[(a, B, i)] - gap[("B", B, i)] for i in I]
                md = sum(d) / len(d); lo, hi = boot(d); p = wilcoxon(d)
                w = sum(x < 0 for x in d); t = sum(x == 0 for x in d); l = sum(x > 0 for x in d)
                print(f"          {a:<8} {gB + md:.3f}  {md:+.3f} [{lo:+.3f},{hi:+.3f}] p={p:.3g} ({w}/{t}/{l})")
                out.append(f"{st},{B},{a},{gB + md:.4f},{md:.4f},{lo:.4f},{hi:.4f},{w},{t},{l},{p:.4g}")
    (base / "summary.csv").write_text("\n".join(out) + "\n")
    print("\nInclusion rule (J120 @50k better, p<0.05; J60 @50k not significantly worse):")
    for a in arms:
        if a == "B": continue
        r = {(x.split(",")[0], x.split(",")[1]): x.split(",") for x in out[1:] if x.split(",")[2] == a}
        j120 = r[("j120", "50000")]; j60 = r[("j60", "50000")]
        ok = float(j120[4]) < 0 and float(j120[10]) < 0.05 and not (float(j60[4]) > 0 and float(j60[10]) < 0.05)
        print(f"  {a:<8} {'RETAIN' if ok else 'no'}  (J120 {float(j120[4]):+.3f} p={j120[10]}; J60 {float(j60[4]):+.3f} p={j60[10]})")

if __name__ == "__main__":
    main(sys.argv[1])
