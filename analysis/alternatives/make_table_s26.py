"""Parse the analysis.txt of rounds 2-4 into alt_results.json (Supplementary Table S26).

  cd analysis/alternatives && python make_table_s26.py
"""
import re
R={}
for d in ('data/round2','data/round3','data/round4'):
    st=b=None
    for l in open(f'{d}/analysis.txt'):
        m=re.match(r'== (J\d+)',l)
        if m: st=m.group(1); continue
        m=re.match(r'\s+(\d+)\s+B\s',l)
        if m: b=int(m.group(1)); continue
        m=re.match(r'\s+(?:(\d+)\s+)?(\S+)\s+[\d.]+\s+([+-][\d.]+) \[([+-][\d.]+),([+-][\d.]+)\] p=(\S+)',l)
        if m and st and b:
            if m.group(1): b=int(m.group(1))
            arm=m.group(2)
            if arm=='B': continue
            R.setdefault(arm,{})[(st,b)]=(float(m.group(3)),float(m.group(4)),float(m.group(5)),m.group(6))
for a,v in R.items(): print(a, {k:v[k] for k in v if k[1] in (5000,50000)})
import json; json.dump({a:{f'{k[0]}_{k[1]}':v[k] for k in v} for a,v in R.items()},open('alt_results.json','w'),indent=0)
