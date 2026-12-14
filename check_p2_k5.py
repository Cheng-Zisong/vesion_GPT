"""Paired fixed-plan comparison on the supplied K5 run. Does not launch PPO."""
import sys, json, argparse
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'P2'))
from p2.tr_sqp import TrustRegionSQP

RUN = ROOT / 'result_v32_newSolution_k5_70Mbit' / '20261213_164705'
OUT = ROOT / 'p2_check'
def case(name):
    cfg = json.loads((RUN/'config/P2_effective.json').read_text())
    if name == 'seed':
        folder, plan = RUN/'P2/iter_00', RUN/'P1/iter_00'
    else:
        folder = plan = RUN/'joint_P1_P2/incumbent'
    U = pd.read_csv(folder/'p2_final_controls.csv')[['u1','u2','u3','u4']].to_numpy()
    return cfg, plan/'p1_plan_best.csv', U

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('backend', choices=['tr','sparse'])
    parser.add_argument('case', choices=['seed','late','perturbed'])
    parser.add_argument('--iterations', type=int)
    args = parser.parse_args()
    cfg, plan, U = case(args.case)
    cls = TrustRegionSQP
    if args.backend == 'sparse':
        from p2.sparse_sqp import SparseSQP
        cls = SparseSQP
    solver = cls(cfg,plan,beams_npz=plan.with_suffix('.npz'))
    out = OUT / (args.case+'_'+args.backend)
    out.mkdir(parents=True,exist_ok=True)
    from run_p2 import save_trajectory, save
    if args.case == 'perturbed':
        from p2.sparse_sqp import SparseSQP, feedback
        from p2.exact_penalty_sqp import r_to_u
        model = SparseSQP(cfg,plan,beams_npz=plan.with_suffix('.npz'))
        K = feedback(*model._linearization(U))
        base = model.integ.run(U,False)
        dx = np.zeros((len(U),12))
        dx[:10,:3] = np.sin(np.arange(1,11)*np.pi/10)[:,None]**2 * [2.,3.,1.5]/model.xs[:3]
        y = model._rollout(dict(U=U,rep=base,zeta=.05),(dx,np.zeros_like(U),0,0),K,1.)
        U = r_to_u(y[:-1].reshape(-1,4),model.ev.omega_max)
        start = model.integ.run(U,False)
        assert model.audit(start)['feasible']
        save_trajectory(out,start,cfg,'perturbed')
    Uf, result, rep = solver.run(U, sqp_max_iter=args.iterations)
    save_trajectory(out,rep,cfg,'p2_final')
    save(out/'summary.json',result)
    from p2.exact_penalty_sqp import validate_original, PenaltyParams
    from p2.flight import Integrator
    from scipy.signal import find_peaks
    from run_p2 import load_seed
    cfg['p2']['dt_integrate'] = .0125
    audit, fine, _ = validate_original(load_seed(out/'p2_final_controls.csv',cfg),
                                       Integrator(cfg),solver.isac,cfg,PenaltyParams.from_cfg(cfg))
    if fine is not None:
        pk, props = find_peaks(fine.fine[:,2],prominence=.1)
        audit.update(peak_times_s=pk*.0125,prominences_m=props['prominences'])
    save(out/'audit_0125.json',audit)
    print(result['baseline'],result['final'],result['elapsed_s'])
