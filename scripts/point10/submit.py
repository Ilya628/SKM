"""Reconstruct the two LSF submissions from archived plans and job logs."""
import argparse, json, os, shlex, subprocess, sys, time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("iterations", choices=[20,100], type=int)
parser.add_argument("--submit", action="store_true")
args = parser.parse_args()
n = args.iterations
here = Path(__file__).resolve().parent
os.chdir(str(here.parents[1]))
src = here / ("k%d" % n)
with open(str(src / "plan.json")) as f:
    plan = json.load(f)
opt = plan["options"]
folder = os.path.abspath(time.strftime("results/point10_k%d_" % n + "%Y%m%d_%H%M%S"))
executables = dict(seq="build/seq", openmp="build/omp", mpi="build/mpi",
                   hybrid="build/hybrid", cuda="stage4_cuda/build/poisson_cuda")
if args.submit:
    for binary in executables.values():
        if not os.access(binary, os.X_OK):
            sys.exit("Missing executable: " + binary)
    os.makedirs(folder)
    with open(folder+"/plan.json","w") as f:
        json.dump(plan,f)
for case in plan["cases"]:
    stage,nx,ny,p,t = case
    name = ("p10_" if n==20 else "k100_") + stage + str(p)
    path = folder + "/" + name
    spec = dict(case=case,exe=os.path.abspath(executables[stage]),folder=folder,
                repeats=list(range(1,opt["repeats"]+1)),iterations=n,profile=opt["profile"])
    cmd = ["bsub","-q","normal","-W","00:20","-n",str(p if stage=="cuda" else 20),
           "-R","span[hosts=1]","-J",name,"-o",path+".%J.out","-e",path+".%J.err"]
    if stage=="cuda":
        cmd += ["-gpu","num=%d:mode=exclusive_process" % p]
    cmd += [sys.executable,str(src/"driver.py"),"--worker",path+".json"]
    print(" ".join(map(shlex.quote,cmd)))
    if args.submit:
        with open(path+".json","w") as f:
            json.dump(spec,f)
        res = subprocess.check_output(cmd).decode().strip()
        print(res)
        with open(folder+"/jobs.jsonl","a") as f:
            f.write(json.dumps([cmd,res])+"\n")
