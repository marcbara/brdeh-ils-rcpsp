import csv,glob,collections,numpy as np,json
import gzip
rows=list(csv.DictReader(gzip.open('data/timing_runs.csv.gz','rt')))
V=['V0','V5','V6','V7sb']
blk=collections.defaultdict(dict)
for r in rows: blk[(r['instance'],int(r['seed_idx']))][r['variant']]=(int(r['cpu_ns'])/1e9,int(r['wall_ns'])/1e9)
rng=np.random.default_rng(20261210); R={}
def gci(x):
    x=np.array(x); bs=rng.integers(0,len(x),(20000,len(x))); m=x[bs].mean(1)
    return [float(np.exp(x.mean())),float(np.exp(np.quantile(m,.025))),float(np.exp(np.quantile(m,.975)))]
for s in ('j30','j60','j120'):
    B={k:v for k,v in blk.items() if k[0].startswith(s+'/')}; insts=sorted({k[0] for k in B})
    R[s]=dict(n=len(insts),blocks=len(B),
      cpu={v:float(np.mean([b[v][0] for b in B.values()])) for v in V},
      wall={v:float(np.mean([b[v][1] for b in B.values()])) for v in V},
      cw={v:float(np.mean([b[v][0]/b[v][1] for b in B.values()])) for v in V})
    for a,c in (('V6','V0'),('V6','V5'),('V7sb','V0'),('V7sb','V6')):
        R[s][f'{a}/{c}']={m:gci([np.mean([np.log(B[(i,sd)][a][j]/B[(i,sd)][c][j]) for sd in range(1,11)]) for i in insts]) for m,j in (('cpu',0),('wall',1))}
json.dump(R,open('paper_numbers.json','w'),indent=1)
for s in R:
    print(s,R[s]['n'],R[s]['blocks'],{v:round(R[s]['cpu'][v],3) for v in V},{v:round(R[s]['wall'][v],3) for v in V},{v:round(R[s]['cw'][v],4) for v in V})
    for k in ('V6/V0','V6/V5','V7sb/V0','V7sb/V6'): print('  ',k,[round(x,3) for x in R[s][k]['cpu']],[round(x,3) for x in R[s][k]['wall']])
d=max(abs(R[s][k]['cpu'][0]-R[s][k]['wall'][0]) for s in R for k in ('V6/V0','V6/V5','V7sb/V0','V7sb/V6')); print('max cpu-wall ratio diff',round(d,4))
comp=[(r['instance'],r['variant'],int(r['compile_ns'])/1e6) for r in rows if int(r['compile_ns'])>0]; print('compile',comp)
print('gc share', sum(int(r['gc_ns']) for r in rows)/sum(int(r['wall_ns']) for r in rows))
