from __future__ import print_function
import json,os,statistics,sys
r=sys.argv[1]; result={}
for p in (1,2):
    a=[json.load(open(os.path.join(r,'gpu%d_r%d.json'%(p,i)))) for i in (1,2,3)]
    result[str(p)]={'iterations':[x['iterations'] for x in a],
                    'solve_times':[x['wall_seconds'] for x in a],
                    'median_solve_seconds':statistics.median(x['wall_seconds'] for x in a),
                    'converged':[x['converged'] for x in a]}
result['speedup_2_vs_1']=result['1']['median_solve_seconds']/result['2']['median_solve_seconds']
result['efficiency_2_vs_1']=result['speedup_2_vs_1']/2
result['scope']='Same large mesh, 1000 PCG iterations. CPU speedup not measured.'
with open(os.path.join(r,'summary.json'),'w') as f: json.dump(result,f,indent=2)
print(json.dumps(result,indent=2))
