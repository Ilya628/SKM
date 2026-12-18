#!/usr/bin/env python
"""Collect 10 measured runs per case and separate per-rank profiles; no report edits."""
from __future__ import print_function
import csv, glob, io, json, math, os, re, sys
folder=sys.argv[1]
with open(os.path.join(folder,'plan.json')) as f: plan=json.load(f)
expected=plan['options']['repeats']
limited=plan['options']['iterations']
def decode(path,key):
    found=[]
    with open(path) as f:
        for line in f:
            if key=='sections':
                k=line.find('TIMING ')
                if k<0: continue
                line=line[k+7:]
            else:
                k=line.find('{')
                if k<0: continue
                line=line[k:]
            try: value=json.loads(line.strip())
            except ValueError: continue
            if key in value: found.append(value)
    return found

def median(a):
    a=sorted(a); n=len(a)
    return (a[(n-1)//2]+a[n//2])/2.

records=[]; grouped={}; profiles=[]
for case in plan['cases']:
    stage,nx,ny,p,t=case
    name='%s_%d_%d_p%d_t%d'%(stage,nx,ny,p,t)
    times=[]
    for r in range(1,expected+1):
        stem=os.path.join(folder,name+'_r%02d'%r)
        results=decode(stem+'.json','converged')
        assert len(results)==1, stem
        value=results[0]
        assert value['nx']==nx and value['ny']==ny, stem
        assert value.get('processes',1)==p and value.get('threads',1)==t, stem
        assert value['converged'] or (limited>0 and value['iterations']==limited), stem
        timing=decode(stem+'.err','sections')
        assert len(timing)==p and {v['rank'] for v in timing}==set(range(p)),stem
        assert all(not v['detailed'] and v['benchmark_iterations']==limited for v in timing),stem
        record=dict(stage=stage,nx=nx,ny=ny,processes=p,threads=t,repeat=r,
                    iterations=value['iterations'],converged=value['converged'],benchmark_iterations=limited,
                    solve_seconds=value['wall_seconds'])
        for phase in ('initialization','solve','output','finalization','program_total'):
            record[phase+'_max_seconds']=max(v['sections'][phase]['seconds'] for v in timing)
        assert record['program_total_max_seconds']>0
        times.append(record); records.append(record)
    grouped[tuple(case)]=times
    stem=os.path.join(folder,name+'_profile')
    if os.path.exists(stem+'.err'):
        timing=decode(stem+'.err','sections')
        assert len(timing)==p and all(v['detailed'] for v in timing),stem
        profiles.append(dict(case=case,ranks=timing))

summary=[]
for case,rs in sorted(grouped.items()):
    stage,nx,ny,p,t=case
    ref=grouped[('seq',nx,ny,1,1)]
    seconds=[r['solve_seconds'] for r in rs]
    mean=sum(seconds)/len(seconds)
    stdev=math.sqrt(sum((x-mean)**2 for x in seconds)/(len(seconds)-1))
    total=[r['program_total_max_seconds'] for r in rs]
    speedup=median([r['solve_seconds'] for r in ref])/median(seconds)
    total_speedup=median([r['program_total_max_seconds'] for r in ref])/median(total)
    resources=p*t # CUDA: resources are GPUs, CPU: processes times threads.
    summary.append(dict(stage=stage,nx=nx,ny=ny,processes=p,threads=t,repeats=expected,
        iterations_min=min(r['iterations'] for r in rs),iterations_max=max(r['iterations'] for r in rs),
        solve_mean_seconds=mean,solve_median_seconds=median(seconds),solve_stdev_seconds=stdev,
        program_median_seconds=median(total),solve_speedup=speedup,solve_efficiency=speedup/resources,
        program_speedup=total_speedup,program_efficiency=total_speedup/resources,
        benchmark_iterations=limited))
# utf8-compatible CSV without requiring NumPy/Pandas; Python 2 needs binary output.
def write_csv(filename,rows):
    fields=list(sorted(rows[0]))
    with open(os.path.join(folder,filename),'wb' if sys.version_info[0]<3 else 'w') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
write_csv('runs.csv',records); write_csv('summary.csv',summary)
with open(os.path.join(folder,'profiles.json'),'w') as f: json.dump(profiles,f,indent=2)
print('Checked %d measured runs; wrote runs.csv, summary.csv and profiles.json.'%len(records))
print('Profiles are per rank; maxima of different sections must not be added together.')
