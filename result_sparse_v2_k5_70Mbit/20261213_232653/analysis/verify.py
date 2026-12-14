"""Replay the accepted control history with the final P1 schedule and beam snapshot."""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from scipy.signal import find_peaks

OUT = Path(__file__).resolve().parent
RUN = OUT.parent
ROOT = RUN.parents[1]
sys.path.insert(0, str(ROOT/'P2'))
from run_p2 import load_seed, save
from p2.flight import Integrator
from p2.fixed_beam import FixedP1WithBeams, FixedBeamISAC
from p2.exact_penalty_sqp import PenaltyParams, validate_original

def audit(inc, out,plan_stem=None):
    cfg = json.loads((RUN/'config/P2_effective.json').read_text(encoding='utf8'))
    p1 = yaml.safe_load((RUN/'config/P1_effective.yaml').read_text(encoding='utf8'))
    sc = p1['scenario']
    stem = plan_stem or inc/'p1_plan_best'
    plan = FixedP1WithBeams(stem.with_suffix('.csv'), cfg, beams_npz=stem.with_suffix('.npz'))
    isac = FixedBeamISAC(cfg, plan)
    raw = json.loads(stem.with_suffix('.json').read_text(encoding='utf8'))
    U = load_seed(inc/'p2_final_controls.csv',cfg)
    checks = {}
    completed = np.sum(plan.local+plan.bs_compute,axis=0)
    demand = np.asarray(sc['D_bits'])
    delta = sc['delta_s']
    uav = np.cumsum(plan.sensing-plan.local-plan.offload,axis=0)
    bs = np.cumsum(plan.offload-plan.bs_compute,axis=0)
    prev_u = np.vstack([np.zeros(len(demand)),uav[:-1]])
    prev_b = np.vstack([np.zeros(len(demand)),bs[:-1]])
    total = np.cumsum(plan.local+plan.bs_compute,axis=0)
    tol = float(p1['ppo']['feasibility_tol'])
    bit_tol = tol*np.maximum(1.,demand)
    def completion(slack):
        return np.asarray([np.flatnonzero(row>=goal)[0]+1 if np.any(row>=goal) else np.nan
                           for row,goal in zip(total.T,demand-slack)])*delta
    ft = completion(bit_tol)
    checks.update(completion_tolerance_bits=bit_tol, time_with_1bit_slack_s=completion(1.),
                  max_pending_fraction=float(np.sum((abs(uav[-1])+abs(bs[-1]))/demand)))
    checks.update(
        task_completed_bits=completed,
        task_sensed_bits=plan.sensing.sum(axis=0),task_completion_s=ft,
        terminal_uav_bits=uav[-1],terminal_bs_bits=bs[-1],
        max_rf_W=plan.p_rf_w.max(),max_rf_diff_W=abs(plan.p_rf_w-plan.p_rf_plan_w).max(),
        max_uav_overspend_bits=np.max(plan.local+plan.offload-prev_u),
        max_bs_overspend_bits=np.max(plan.bs_compute-prev_b))
    checks['plan_ok']=bool(checks['max_pending_fraction']<=tol+1e-12
                           and np.all(abs(completed-demand)<=bit_tol)
                           and np.all(abs(plan.sensing.sum(axis=0)-demand)<=bit_tol)
                           and max(checks['max_uav_overspend_bits'],checks['max_bs_overspend_bits'])<=1e-3
                           and np.allclose(ft,raw['completion_times_s'],atol=1e-6)
                           and checks['max_rf_W']<=p1['isac']['Pmax_W']+1e-6
                           and checks['max_rf_diff_W']<=1e-6
                           and np.max(plan.local @ sc['nu_cycles_per_bit'])<=p1['mec']['FU_Hz']*delta+1.
                           and np.max(plan.bs_compute @ sc['nu_cycles_per_bit'])<=p1['mec']['FB_Hz']*delta+1.)
    for step in (.05,.025,.0125,.00625,.003125):
        cfg['p2']['dt_integrate']=step
        par=PenaltyParams.from_cfg(cfg)
        par.speed_tol_mps=1e-8
        audit, rep, fb=validate_original(U,Integrator(cfg),isac,cfg,par)
        if rep is not None:
            pk,props=find_peaks(rep.fine[:,2],prominence=.1)
            audit.update(peak_time_s=pk*step,peak_prominence_m=props['prominences'],
                         height_total_variation_m=abs(np.diff(rep.fine[:,2])).sum(),
                         J_recomputed=sc['mu_E']*audit['E_total_J']/sc['Emax_J']+sc['mu_T']*ft.mean()/sc['T_s'])
            if step==.003125 and out is not None:
                pd.DataFrame(dict(t_s=np.arange(len(rep.fine))*step,x_m=rep.fine[:,0],y_m=rep.fine[:,1],
                    z_m=rep.fine[:,2],vh_m_s=np.linalg.norm(rep.fine[:,3:5],axis=1),
                    vz_m_s=rep.fine[:,5],Eprop_J=rep.fine[:,12])).to_csv(out/'fine_replay.csv',index=False)
                pd.DataFrame(dict(time_s=plan.times,comm_active=fb.comm_active,sense_active=fb.sense_active,
                    gamma_c=fb.gamma_c,gamma_c_req=fb.gamma_c_req,gamma_s=fb.gamma_s,gamma_s_req=fb.gamma_s_req,
                    rf_W=plan.p_rf_w)).to_csv(out/'sinr_replay.csv',index=False)
        checks[str(step)]=audit
    checks['all_ok']=bool(checks['plan_ok'] and all(checks[str(t)]['feasible'] for t in (.05,.025,.0125,.00625,.003125))
                          and abs(checks['0.05']['J_recomputed']-float(raw['raw_joint_cost']))<1e-7)
    if out is None:
        return checks
    save(out/'audit.json',checks)
    print('Plan',checks['plan_ok'],'Completion',ft,'all_ok',checks['all_ok'])
    for t in (.05,.025,.0125,.00625,.003125):
        s=checks[str(t)]
        print(t,{key:s.get(key) for key in ['J_recomputed','feasible','E_prop_J','terminal_pos_error_m',
                 'terminal_speed_m_s','alt_min_m','min_sinr_rel_margin','peak_time_s','peak_prominence_m']})
    return checks

if __name__ == '__main__':
    audit(RUN/'joint_P1_P2/incumbent',OUT)

