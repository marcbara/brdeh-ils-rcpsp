# Mean and best-of-ten gaps of V7sb at 1k/5k/50k from its archived trajectories.
import csv,gzip,collections
from pathlib import Path
from pathlib import Path as _P
R=str(_P(__file__).resolve().parents[2])+'/'
def parse_sm_cpm(path):
    lines = Path(path).read_text().splitlines()
    n = int(lines[5].split()[-1]); succ=[[int(x)-1 for x in lines[18+i].split()[3:]] for i in range(n)]
    base = 18 + n + 4; dur = [int(lines[base+i].split()[2]) for i in range(n)]; es=[0]*n
    for i,t in enumerate(succ):
        for j in t: es[j]=max(es[j],es[i]+dur[i])
    return max(e+d for e,d in zip(es,dur))
opt={r['instance']:int(r['optimal_makespan']) for r in csv.DictReader(open(R+'solvers/br-deh/experiments/j30_optimal.csv'))}
B=(1000,5000,50000)
best=collections.defaultdict(lambda:{b:10**9 for b in B})
for r in csv.DictReader(gzip.open(R+'analysis/v7/data/V7sb_traj.csv.gz','rt')):
    s=int(r['schedules']); m=int(r['makespan']); d=best[(r['instance'],r['seed_idx'])]
    for b in B:
        if s<=b and m<d[b]: d[b]=m
# cross-check 50k against runs file
cap={(r['instance'],r['seed_idx']):int(r['makespan_at_cap']) for r in csv.DictReader(gzip.open(R+'analysis/v7/data/V7sb_runs.csv.gz','rt'))}
assert all(best[k][50000]==cap[k] for k in cap), 'traj/runs mismatch'
inst=collections.defaultdict(dict)
for (i,sd),d in best.items(): inst[i][sd]=d
for st in ('j30','j60','j120'):
    I=[i for i in inst if i.startswith(st+'/')]
    ref={i:(opt[i.split('/')[1]] if st=='j30' else parse_sm_cpm(R+'solvers/br-deh/inputs/'+i)) for i in I}
    out=[]
    for b in B:
        mean=sum(sum(100*(inst[i][s][b]-ref[i])/ref[i] for s in inst[i])/len(inst[i]) for i in I)/len(I)
        bst=sum(100*(min(inst[i][s][b] for s in inst[i])-ref[i])/ref[i] for i in I)/len(I)
        out.append(f'{b}: mean {mean:.3f} best10 {bst:.3f}')
    print(st,len(I),set(len(inst[i]) for i in I),' | '.join(out))
