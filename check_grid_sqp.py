"""Replay a frozen P2 problem. Use the exact plan and beam snapshot from that AO round."""
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'P2'))
from run_p2 import load_seed, save, save_trajectory
from p2.sparse_sqp_v2 import GridSQP

def frozen(run,k,*,timing=True):
    cfg=json.loads((run/'config/P2_effective.json').read_text(encoding='utf8'))
    cfg['p2']['sparse_timing']=timing
    r=run/f'P2/iter_{k:02}'
    h=pd.read_csv(run/'joint_P1_P2/joint_history.csv')
    prev=0 if k==1 else int(h[h.outer_iter==k-1].iloc[0].incumbent_round)
    name='p1_plan_best.csv' if prev==0 else Path(h[h.outer_iter==prev].iloc[0].p1_plan_csv).name
    plan=run/f'P1/iter_{prev:02}'/name
    assert plan.read_bytes()==(r/'p1_plan_used.csv').read_bytes()
    return GridSQP(cfg,plan,beams_npz=plan.with_suffix('.npz')),load_seed(r/'baseline_controls.csv',cfg)

if __name__=='__main__':
    run=ROOT/'result_sparse_k5_70Mbit/20261213_202544'
    k=int(sys.argv[1])
    out=ROOT/'p2_check'/sys.argv[2]
    out.mkdir(exist_ok=True,parents=True)
    solver,u=frozen(run,k,timing='--no-timing' not in sys.argv)
    orig=solver._select
    def capture(arc,b):
        np.savez(out/'archive.npz',U=[a[1] for a in arc],E=[a[0] for a in arc])
        return orig(arc,b)
    solver._select=capture
    u,res,rep=solver.run(u,sqp_max_iter=10)
    save(out/'summary.json',res)
    save_trajectory(out,rep,solver.cfg,'p2_final')
    print('done',res['status'],res['elapsed_s'],rep.Eprop)
