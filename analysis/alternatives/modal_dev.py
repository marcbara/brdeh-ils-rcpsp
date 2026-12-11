"""Development rounds of the alternative ILS designs, on Modal.

One container per instance: experiments/alternatives_driver.jl over seeds 21-30 and all
arms, 50 000 schedules. Makespans are deterministic, so the cloud only changes the
wall time; cpu_s from Modal must NOT be used as a timing result.

  modal run analysis/alternatives/modal_dev.py --listfile analysis/alternatives/dev_instances.txt --arms B,W,SP,H,D,SA,V,VH,V10 --out analysis/alternatives/data/round1

Resumable: finished instances are stored as <out>/blocks/<instance>.json and skipped.
"""
from __future__ import annotations
import json, os, subprocess, time
from pathlib import Path
import modal

SRC = Path(__file__).resolve().parents[2]
THREAD_ENV = {"JULIA_NUM_THREADS": "1", "JULIA_NUM_GC_THREADS": "1",
              "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}

def _ign(p: Path) -> bool:
    return p.name in ("__pycache__", ".git") or "runs" in p.parts

image = (
    modal.Image.from_registry("julia:1.11.9-bookworm", add_python="3.12")
    .env(THREAD_ENV | {"JULIA_DEPOT_PATH": "/opt/julia-depot"})
    .add_local_file(SRC / "Project.toml", "/w/Project.toml", copy=True)
    .add_local_file(SRC / "Manifest.toml", "/w/Manifest.toml", copy=True)
    .run_commands("cd /w && julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'")
    .add_local_dir(SRC / "harness", "/w/harness", copy=True, ignore=_ign)
    .add_local_dir(SRC / "experiments", "/w/experiments", copy=True, ignore=_ign)
    .add_local_dir(SRC / "solvers/br-deh", "/w/solvers/br-deh", copy=True, ignore=_ign)
)
app = modal.App("brdeh-ils-alternatives-dev")

@app.function(image=image, cpu=1.0, memory=2048, timeout=1800, max_containers=100,
              retries=1, env=THREAD_ENV)
def run_instance(instance: str, seeds: str, arms: str, budget: int) -> dict:
    t0 = time.time()
    Path("/tmp/one.txt").write_text(instance + "\n")
    cmd = ["julia", "--project=.", "experiments/alternatives_driver.jl", "/tmp/one.txt", seeds, arms,
           str(budget), "/tmp/out"]
    r = subprocess.run(cmd, cwd="/w", capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{instance}: exit {r.returncode}\n{r.stderr[-4000:]}")
    model = [x for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name")]
    return {"instance": instance, "runs": Path("/tmp/out_runs.csv").read_text(),
            "traj": Path("/tmp/out_traj.csv").read_text(),
            "cpu_model": model[0] if model else "?", "wall_s": time.time() - t0}

@app.local_entrypoint()
def main(listfile: str, arms: str, out: str, seeds: str = "21:30", budget: int = 50000):
    base = Path(out)
    blocks = base / "blocks"; blocks.mkdir(parents=True, exist_ok=True)
    insts = [x.strip() for x in Path(listfile).read_text().splitlines() if x.strip()]
    done = {json.loads(p.read_text())["instance"] for p in blocks.glob("*.json")}
    todo = [i for i in insts if i not in done]
    a, b = map(int, seeds.split(":"))
    print(json.dumps({"instances": len(insts), "todo": len(todo), "arms": arms, "seeds": seeds,
                      "runs_todo": len(todo) * (b - a + 1) * len(arms.split(","))}), flush=True)
    fails = 0
    for res in run_instance.starmap([(i, seeds, arms, budget) for i in todo],
                                    order_outputs=False, return_exceptions=True):
        if isinstance(res, Exception):
            fails += 1; print("FAIL", repr(res)[:500], flush=True); continue
        p = blocks / (res["instance"].replace("/", "-") + ".json")
        tmp = p.with_suffix(".tmp"); tmp.write_text(json.dumps(res)); tmp.replace(p)
        done.add(res["instance"])
        print(f"done {len(done)}/{len(insts)} {res['instance']} {res['wall_s']:.0f}s", flush=True)
    if fails:
        raise SystemExit(f"{fails} instances failed; rerun to resume")
    # merge in list order
    runs, traj = [], []
    for i in insts:
        r = json.loads((blocks / (i.replace("/", "-") + ".json")).read_text())
        rl = r["runs"].splitlines(); tl = r["traj"].splitlines()
        if not runs: runs.append(rl[0]); traj.append(tl[0])
        runs += rl[1:]; traj += tl[1:]
    (base / "runs.csv").write_text("\n".join(runs) + "\n")
    (base / "traj.csv").write_text("\n".join(traj) + "\n")
    print(json.dumps({"merged_runs": len(runs) - 1, "out": str(base)}), flush=True)
