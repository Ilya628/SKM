#!/usr/bin/env python
"""Plan/submit 10-repeat CPU/GPU experiments. Python 2.7/3, standard library.
No calculations are submitted unless --submit is explicitly supplied.
"""
from __future__ import print_function
import argparse, csv, glob, io, json, math, os, shutil, subprocess, sys, time
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCES={'seq':'stage1_openmp/src/poisson.c','openmp':'stage1_openmp/src/poisson.c',
         'mpi':'stage2_mpi/src/poisson_mpi.c','hybrid':'stage3_hybrid/src/poisson_hybrid.c',
         'cuda':'stage4_cuda/src/poisson_cuda.cu'}

def cases(args):
    result=[]
    if args.point10:
        if not args.nx: raise ValueError('Point 10 requires a new large mesh')
        return [('seq',args.nx,args.ny,1,1),('openmp',args.nx,args.ny,1,160),('mpi',args.nx,args.ny,20,1),('hybrid',args.nx,args.ny,20,8),('cuda',args.nx,args.ny,1,1),('cuda',args.nx,args.ny,2,1)]
    grids=[(args.nx,args.ny)] if args.nx else [(80,80),(400,600),(800,1200)]
    stages=(['openmp','mpi','hybrid','cuda'] if args.stage=='all' else ['openmp','mpi','hybrid'] if args.stage=='cpu' else [args.stage])
    for nx,ny in grids:
        result.append(('seq',nx,ny,1,1))
        for stage in stages:
            if stage=='openmp':
                for t in ([1,4,16] if nx==80 else ([1,2,4,8,16,160] if nx==400 else [1,4,8,16,32,160])):
                    result.append((stage,nx,ny,1,t))
            elif stage=='mpi':
                for p in ([1,2,4] if nx==80 else ([1,2,4,8,16,20] if nx==400 else [1,4,8,16,20,32])):
                    result.append((stage,nx,ny,p,1))
            elif stage=='hybrid':
                combos=[(1,4),(2,4)] if nx==80 else [(2 if nx==400 else 4,t) for t in (1,2,4,8)]+[(20,8)]
                for p,t in combos: result.append((stage,nx,ny,p,t))
            else:
                for p in (1,2): result.append((stage,nx,ny,p,1))
    if not args.nx and args.stage in ('openmp','all','cpu'):
        result.extend([('seq',20,20,1,1),('seq',40,40,1,1)])
    return result

def name(case):
    stage,nx,ny,p,t=case
    return '%s_%d_%d_p%d_t%d'%(stage,nx,ny,p,t)

def estimate(case,args):
    if args.estimate: return args.estimate
    stage,nx,ny,p,t=case
    # Conservative measured baselines, not promised GPU/hybrid performance.
    seq={20:.01,40:.02,80:.1,400:10.,800:80.}[nx]
    if stage in ('seq','cuda'): return seq
    return max(.1,seq/max(1.,.5*(p*t)))

def split(case,args):
    seconds=estimate(case,args)
    # 120 s scheduler/setup margin; warm-up plus a separately profiled launch.
    available=1200-120-1.5*seconds-(3*seconds if args.profile else 0)
    cap=int(available/(1.5*seconds))
    if cap<1: raise ValueError('Estimate too large for 20 min; reduce benchmark iterations')
    jobs=int(math.ceil(float(args.repeats)/cap))
    size=int(math.ceil(float(args.repeats)/jobs))
    return [list(range(i,min(i+size-1,args.repeats)+1)) for i in range(1,args.repeats+1,size)]

def command(case,exe,iterations):
    stage,nx,ny,p,t=case
    cmd=[exe,'--nx',str(nx),'--ny',str(ny)]
    if stage in ('openmp','hybrid'): cmd+=['--threads',str(t)]
    if iterations: cmd+=['--benchmark-iterations',str(iterations)]
    return cmd

def worker(manifest):
    assert os.environ.get('LSB_JOBID'), 'Worker must run inside LSF'
    with open(manifest) as f: spec=json.load(f)
    case=spec['case']; stage,nx,ny,p,t=case
    env=os.environ.copy(); env.update(OMP_NUM_THREADS=str(t),OMP_DYNAMIC='FALSE',OMP_THREAD_LIMIT='160',OMP_PROC_BIND='FALSE',LC_ALL='C')
    cmd=command(case,spec['exe'],spec['iterations'])
    if stage in ('mpi','hybrid','cuda'): cmd=['mpiexec','-n',str(p)]+cmd
    folder=spec['folder']; prefix=os.path.join(folder,name(case))
    with open(prefix+'_environment_'+str(spec['repeats'][0])+'.txt','w') as f:
        for c in (['hostname'],['lscpu'],['mpiexec','--version']):
            subprocess.call(c,stdout=f,stderr=f,env=env)
        f.write(json.dumps({k:v for k,v in env.items() if k.startswith(('LSB_','OMP_'))},indent=2))
    def run(label,extra):
        dest=prefix+'_'+label
        print('Running '+dest); sys.stdout.flush()
        with open(dest+'.json','w') as out,open(dest+'.err','w') as err:
            subprocess.check_call(cmd+extra,stdout=out,stderr=err,env=env)
        print('Completed '+dest); sys.stdout.flush()
    run('warmup%d'%spec['repeats'][0],[])
    for r in spec['repeats']:
        run('r%02d'%r,[])
    if spec['profile']: run('profile',['--profile'])
    if nx==80 and spec['repeats'][0]==1: run('check',['--output',prefix+'_solution.csv'])

def submit(args,cs):
    folder=os.path.join(ROOT,'results','stages_'+time.strftime('%Y%m%d_%H%M%S'))
    os.makedirs(os.path.join(folder,'bin')); shutil.copy2(__file__,os.path.join(folder,'driver.py'))
    with open(os.path.join(folder,'plan.json'),'w') as f: json.dump(dict(options=vars(args),cases=cs),f,indent=2)
    built={}
    for stage in sorted(set(c[0] for c in cs)):
        source=os.path.join(folder,stage+os.path.splitext(SOURCES[stage])[1])
        shutil.copy2(os.path.join(ROOT,SOURCES[stage]),source)
        exe=os.path.join(folder,'bin',stage)
        if stage=='cuda':
            buildroot=os.path.join(folder,'cuda_build')
            os.makedirs(os.path.join(buildroot,'src'))
            shutil.copy2(source,os.path.join(buildroot,'src','poisson_cuda.cu'))
            shutil.copy2(os.path.join(ROOT,'stage4_cuda','Makefile'),os.path.join(buildroot,'Makefile'))
            cmd=['make','-C',buildroot,'ARCH='+args.arch,'HOST_COMP='+args.host_comp]
            exe=os.path.join(buildroot,'build','poisson_cuda')
        else:
            cmd=['mpicc' if stage in ('mpi','hybrid') else 'gcc','-std=c11','-O3','-Wall','-Wextra']
            if stage in ('openmp','hybrid'): cmd+=['-fopenmp']
            cmd += [source,'-o',exe,'-lm']
        subprocess.check_call(cmd); built[stage]=exe
        with open(os.path.join(folder,stage+'_build.json'),'w') as f: json.dump(cmd,f)
    for case in cs:
        stage,nx,ny,p,t=case; prefix=os.path.join(folder,name(case))
        for i,repeats in enumerate(split(case,args)):
            spec=dict(case=case,exe=built[stage],folder=folder,repeats=repeats,iterations=args.iterations,profile=args.profile and i==0)
            manifest=prefix+'_batch%d.json'%i
            with open(manifest,'w') as f: json.dump(spec,f)
            slots=p if stage=='cuda' else max(20,p) if stage in ('mpi','hybrid') else 20
            resource='span[hosts=1]' if slots<=20 else 'span[ptile=20]'
            submit_cmd=['bsub','-q',args.gpu_queue if stage=='cuda' else args.queue,'-W','00:20','-n',str(slots),'-R',resource,
                '-J','skm_'+stage,'-o',prefix+'_batch%d.%%J.out'%i,'-e',prefix+'_batch%d.%%J.err'%i]
            if stage=='cuda': submit_cmd+=['-gpu','num=%d:mode=exclusive_process'%p]
            if args.dependency: submit_cmd+=['-w','done(%d)'%args.dependency]
            submit_cmd += [sys.executable,os.path.join(folder,'driver.py'),'--worker',manifest]
            subprocess.check_call(submit_cmd)
    with open(os.path.join(folder,'plan.json'),'w') as f: json.dump(dict(options=vars(args),cases=cs),f,indent=2)
    print('Results: '+folder)

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--point10',action='store_true',help='Only six full-node configurations on a new mesh'); a.add_argument('--worker'); a.add_argument('--stage',choices=['openmp','mpi','hybrid','cuda','cpu','all'],default='mpi')
    a.add_argument('--repeats',type=int,default=10); a.add_argument('--nx',type=int); a.add_argument('--ny',type=int)
    a.add_argument('--estimate',type=float,help='Conservative seconds per unprofiled solve, from a pilot')
    a.add_argument('--iterations',type=int,default=0,help='Explicit incomplete benchmark: max K iterations, same K for every version')
    a.add_argument('--gpu-queue',default='normal'); a.add_argument('--queue',default='normal'); a.add_argument('--arch',default='sm_60'); a.add_argument('--host-comp',default='mpicc')
    a.add_argument('--no-profile',dest='profile',action='store_false'); a.set_defaults(profile=True)
    a.add_argument('--dependency',type=int,help='Wait for successful completion of an LSF check job')
    a.add_argument('--submit',action='store_true')
    args=a.parse_args()
    if args.worker: return worker(args.worker)
    if args.repeats<10: a.error('Use at least 10 measured repetitions')
    if bool(args.nx)!=bool(args.ny): a.error('Specify both --nx and --ny')
    if args.nx and not args.estimate: a.error('New meshes need --estimate from a short pilot; do not guess their duration')
    if args.estimate is not None and (args.estimate<=0 or math.isnan(args.estimate) or math.isinf(args.estimate)): a.error('Estimate must be positive')
    if args.nx and not (4<=args.nx<=32768 and 4<=args.ny<=32768): a.error('Mesh intervals must be between 4 and 32768')
    if args.iterations<0: a.error('Iterations must be nonnegative')
    cs=cases(args)
    for case in cs:
        batches=split(case,args)
        extra=0
        print('%s: %d measurements, %d job(s) + %d auxiliary, estimate %.1fs/solve'%(name(case),args.repeats,len(batches),extra,estimate(case,args)))
    print('Warm-ups/profile runs excluded from speedup statistics. Walltime per job: 20 min.')
    if args.submit: submit(args,cs)
    else: print('PLAN ONLY. Add --submit on Polus after checking the plan.')
if __name__=='__main__': main()
