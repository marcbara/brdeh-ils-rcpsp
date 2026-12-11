import csv,glob,collections,numpy as np,json
import gzip
rows=list(csv.DictReader(gzip.open('data/timing_runs.csv.gz','rt')))
V=['V0','V5','V6','V7sb']
blk=collections.defaultdict(dict)
for r in rows: blk[(r['instance'],int(r['seed_idx']))][r['variant']]=(int(r['cpu_ns'])/1e9,int(r['wall_ns'])/1e9)
rng=np.random.default_rng(20261210); out={}
def gci(x):
    x=np.array(x); bs=rng.integers(0,len(x),(20000,len(x))); m=x[bs].mean(1)
    return float(np.exp(x.mean())),float(np.exp(np.quantile(m,.025))),float(np.exp(np.quantile(m,.975)))
print('set  | mean wall s/run: V0 V5 V6 V7 | cpu/wall')
for s in ('j30','j60','j120'):
    B={k:v for k,v in blk.items() if k[0].startswith(s+'/')}
    mw={v:np.mean([b[v][1] for b in B.values()]) for v in V}
    cw=np.mean([b[v][0]/b[v][1] for b in B.values() for v in V])
    print(s, ' '.join(f'{v}={mw[v]:.3f}' for v in V), f'cpu/wall={cw:.3f}')
    out[s]={'mean_wall':mw}
    insts=sorted({k[0] for k in B})
    for a,c in (('V5','V0'),('V6','V0'),('V7sb','V0'),('V6','V5'),('V7sb','V6')):
        lw=[np.mean([np.log(B[(i,sd)][a][1]/B[(i,sd)][c][1]) for sd in range(1,11)]) for i in insts]
        lc=[np.mean([np.log(B[(i,sd)][a][0]/B[(i,sd)][c][0]) for sd in range(1,11)]) for i in insts]
        w=gci(lw); cc=gci(lc)
        print(f'   {a}/{c}: wall {w[0]:.3f} [{w[1]:.3f},{w[2]:.3f}]  cpu {cc[0]:.3f} [{cc[1]:.3f},{cc[2]:.3f}]  n={len(insts)}')
        out[s][f'{a}/{c}']={'wall':w,'cpu':cc}
json.dump(out,open('ratios.json','w'),indent=1,default=float)
# drift check: J120 V0 time vs order (first vs last quarter)
for s in ('j120',):
    o=[(int(r['order']),int(r['wall_ns'])/1e9) for r in rows if r['instance'].startswith(s) and r['variant']=='V0']
    o.sort(); q=len(o)//4
    print('V0 j120 wall first quarter %.3f last quarter %.3f'%(np.mean([x[1] for x in o[:q]]),np.mean([x[1] for x in o[-q:]])))
