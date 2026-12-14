from __future__ import annotations
import argparse
from copy import deepcopy
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import sys
import traceback
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from p2.flight import Integrator,mixer
from p2.trust_axes import transferable

_TIMESTAMP_RE=re.compile(r'^\d{8}_\d{6}$')


def load_config(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path,obj):
    def default(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,(np.bool_,)):return bool(x)
        if isinstance(x,(np.integer,)):return int(x)
        if isinstance(x,(np.floating,)):return float(x)
        if isinstance(x,Path):return str(x)
        raise TypeError(str(type(x)))
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=default),encoding='utf-8')


def _timestamp_score(path:Path):
    """Prefer timestamped P1 result folders; otherwise use file mtime."""
    for part in reversed(path.parts):
        if _TIMESTAMP_RE.fullmatch(part):
            try:
                return (1,datetime.strptime(part,'%Y%m%d_%H%M%S').timestamp(),path.stat().st_mtime)
            except (ValueError,OSError):
                break
    try:mtime=path.stat().st_mtime
    except OSError:mtime=0.0
    return (0,mtime,mtime)


def find_latest_p1_plan(extra_roots=None):
    """Find the newest p1_plan_best.csv, with packaged data as final fallback.

    Search order is not used as the ranking criterion.  Timestamped experiment
    folders (YYYYMMDD_HHMMSS) are preferred and the newest timestamp wins.
    Non-timestamped candidates are ranked by mtime.  The packaged data file is
    used only when no external candidate is found.
    """
    roots=[]
    env=os.environ.get('P1_RESULTS_ROOT','').strip()
    if env:roots.append(Path(env).expanduser())
    for r in extra_roots or []:
        roots.append(Path(r).expanduser())
    roots.extend([Path.cwd(),ROOT.parent])

    # Deduplicate roots while preserving order.
    uniq=[];seen=set()
    for r in roots:
        try:key=str(r.resolve())
        except OSError:key=str(r.absolute())
        if key not in seen:
            seen.add(key);uniq.append(r)

    packaged=(ROOT/'data'/'p1_plan_best.csv').resolve()
    candidates=[]
    for root in uniq:
        if not root.exists():continue
        try:
            found=[root] if root.is_file() and root.name=='p1_plan_best.csv' else root.rglob('p1_plan_best.csv')
            for p in found:
                try:rp=p.resolve()
                except OSError:continue
                if rp==packaged:continue
                if p.is_file():candidates.append(rp)
        except (OSError,PermissionError):
            continue

    # Remove duplicates produced by overlapping search roots.
    candidates=list(dict.fromkeys(candidates))
    if candidates:
        chosen=max(candidates,key=_timestamp_score)
        return chosen,{
            'mode':'AUTO_LATEST_EXTERNAL',
            'searched_roots':[str(r) for r in uniq],
            'candidate_count':len(candidates),
            'selected':str(chosen),
        }
    if packaged.is_file():
        return packaged,{
            'mode':'PACKAGED_FALLBACK',
            'searched_roots':[str(r) for r in uniq],
            'candidate_count':0,
            'selected':str(packaged),
        }
    raise FileNotFoundError('No p1_plan_best.csv found. Use --plan or --plan-search-root, or set P1_RESULTS_ROOT.')


def create_run_output(root):
    root=Path(root).expanduser()
    root.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    out=root/stamp
    if out.exists():
        i=1
        while (root/f'{stamp}_{i:02d}').exists():i+=1
        out=root/f'{stamp}_{i:02d}'
    out.mkdir(parents=True,exist_ok=False)
    return out


def load_seed(path,cfg):
    M=cfg['p2']['M'];dt=cfg['p2']['dt_control'];df=pd.read_csv(path, float_precision='round_trip')
    cols=['u1','u2','u3','u4']
    for c in cols:
        if c not in df:raise ValueError(f'Seed CSV missing column {c}')
    if len(df)!=M:raise ValueError(f'Seed has {len(df)} rows; expected {M}, no compression allowed')
    if 't_start_s' in df and not np.allclose(df['t_start_s'].values,np.arange(M)*dt,atol=1e-9):
        raise ValueError(f"Seed time starts do not match configured {M} x {dt:g} s control grid")
    U=df[cols].to_numpy(float)
    if np.any(~np.isfinite(U)):raise ValueError('Nonfinite seed')
    for m in range(M):
        om=mixer(U[m],cfg['flight']['omega_max'])
        if 'omega1_rad_s' in df:
            old=np.array([df.iloc[m][f'omega{k}_rad_s'] for k in range(1,5)])
            if np.max(abs(om-old))>1e-5:raise ValueError(f'Seed mixer mismatch at row {m+1}')
    return U


def save_trajectory(output,rep,cfg,basename):
    M=len(rep.controls);dt=cfg['p2']['dt_control'];xs=rep.boundary
    names=['x_m','y_m','z_m','vx_m_s','vy_m_s','vz_m_s','phi_rad','theta_rad','psi_rad','phi_dot','theta_dot','psi_dot','Eprop_J']
    df=pd.DataFrame(xs,columns=names);df.insert(0,'time_s',np.arange(M+1)*dt)
    df.to_csv(output/f'{basename}_trajectory.csv',index=False)
    C=pd.DataFrame(rep.controls,columns=['u1','u2','u3','u4']);C.insert(0,'t_start_s',np.arange(M)*dt);C.insert(1,'t_end_s',(np.arange(M)+1)*dt)
    C.to_csv(output/f'{basename}_controls.csv',index=False)


def main():
    p=argparse.ArgumentParser(description='P2 Fixed-Beam Exact Penalty + SQP (V34 / Li 2026) with legacy SCP baseline')
    p.add_argument('--config',default=str(ROOT/'config'/'p2_180.json'))
    p.add_argument('--solver',choices=['exact_penalty_sqp','legacy_scp','trust_region_sqp','sparse_sqp','sparse_sqp_v2'],default=None,
                   help='P2 solver backend (default: exact_penalty_sqp from config).')
    p.add_argument('--sqp-max-iter',type=int,default=None,
                   help='Inner SQP max iterations per penalty continuation step.')
    p.add_argument('--seed',default=str(ROOT/'data'/'initial_control_seed_highres.csv'))
    p.add_argument('--plan',default=None,help='Exact P1 p1_plan_best.csv. If omitted, automatically use the newest file found.')
    p.add_argument('--beams',default=None,help='Optional P1 p1_plan_best.npz containing fixed w_c and w_s beams (defaults to sibling .npz of --plan).')
    p.add_argument('--plan-search-root',action='append',default=[],help='Additional root to recursively search for the newest p1_plan_best.csv; may be repeated.')
    p.add_argument('--output',default=str(ROOT/'result'),help='Output root. Each run is saved under OUTPUT/YYYYMMDD_HHMMSS/.')
    p.add_argument('--run-dir',default=None,help='Exact output directory (used by the joint P1-P2 driver); disables the extra timestamp layer.')
    p.add_argument('--reference-trajectory',default=None,help='Immutable first-round trajectory CSV; shown as a dashed reference in every P2 comparison plot.')
    p.add_argument('--initial-state-trust',default=None,help='V27 JSON containing validated previous XY/Z state radii')
    p.add_argument('--flight-only',action='store_true')
    p.add_argument('--validate-only',action='store_true')
    p.add_argument('--max-iterations',type=int,default=None)
    p.add_argument('--skip-adjoint-check',action='store_true')
    p.add_argument('--skip-initial-restoration',action='store_true',
                   help='Do not restore the initial endpoint error before SCP')
    p.add_argument('--enable-tail-fd',action='store_true',help='Very expensive: 240-variable final 30-s physical-FD correction')
    p.add_argument('--disable-true-endpoint-repair',action='store_true',
                   help='Debug only: disable TRUE endpoint repair')
    args=p.parse_args();cfg=load_config(args.config)
    incoming_trust=load_config(args.initial_state_trust) if args.initial_state_trust else None
    if incoming_trust is not None and not cfg['p2'].get('v27_trust_warmstart',False):
        p.error('--initial-state-trust requires v27_trust_warmstart')
    if args.reference_trajectory is not None and not Path(args.reference_trajectory).expanduser().is_file():
        p.error(f'--reference-trajectory does not exist: {args.reference_trajectory}')
    if args.run_dir:
        out=Path(args.run_dir).expanduser().resolve();out.mkdir(parents=True,exist_ok=True)
    else:
        out=create_run_output(args.output)
    # Timestamped runs are new directories, but keep the stale-error cleanup
    # invariant for compatibility with older regression checks and manual reuse.
    stale_error=out/'error_report.json'
    if stale_error.exists():
        try:stale_error.unlink()
        except OSError:pass
    print(f'[P2] run output: {out}',flush=True)
    try:
        U=load_seed(args.seed,cfg)
        print(f'[P2] loaded {U.shape[0]} x 4 control matrix on dt={cfg["p2"]["dt_control"]:g}s grid',flush=True)
        integ=Integrator(cfg)
        rep=integ.run(U,False)
        save_trajectory(out,rep,cfg,'baseline')
        save(out/'flight_replay_report.json',{'status':'PHYSICAL_REPLAY_COMPLETED','hover_induced_velocity_mps':integ.flight.bemt.hover_vi,'hover_kF':integ.flight.bemt.kF,'hover_kQ':integ.flight.bemt.kQ,'metrics':rep.stats})
        print('[P2] TRUE-BEMT replay',rep.stats,flush=True)
        if args.flight_only:return 0

        if args.plan:
            plan_path=Path(args.plan).expanduser().resolve()
            if not plan_path.is_file():raise FileNotFoundError(f'P1 plan not found: {plan_path}')
            plan_search={'mode':'EXPLICIT','selected':str(plan_path),'candidate_count':1,'searched_roots':[]}
        else:
            plan_path,plan_search=find_latest_p1_plan(args.plan_search_root)
        print(f'[P2] P1 plan: {plan_path} ({plan_search["mode"]})',flush=True)
        shutil.copy2(plan_path,out/'p1_plan_used.csv')
        save(out/'run_manifest.json',{
            'run_directory':str(out.resolve()),
            'created_at_local':datetime.now().astimezone().isoformat(),
            'config':str(Path(args.config).expanduser().resolve()),
            'seed':str(Path(args.seed).expanduser().resolve()),
            'p1_plan':str(plan_path),
            'reference_trajectory':str(Path(args.reference_trajectory).expanduser().resolve()) if args.reference_trajectory else None,
            'p1_plan_selection':plan_search,
            'output_layout':'result/<YYYYMMDD_HHMMSS>/',
            'hierarchical_coarse_to_fine_enabled':bool(cfg['p2'].get('hierarchical_coarse_to_fine_enabled',False)),
            'coarse_control_groups':int(cfg['p2'].get('coarse_control_groups',cfg['p2']['M'])),
            'fine_control_groups':int(cfg['p2'].get('fine_control_groups',cfg['p2']['M'])),
            'physical_control_intervals':int(cfg['p2']['M']),
        })

        solver_kind=str(args.solver or cfg.get('p2',{}).get('solver','exact_penalty_sqp')).strip().lower()
        beams_arg=str(Path(args.beams).expanduser().resolve()) if args.beams else None
        if solver_kind=='exact_penalty_sqp':
            from p2.exact_penalty_sqp import P2ExactPenaltySQP
            solver=P2ExactPenaltySQP(cfg,str(plan_path),progress_log=out/'p2_progress.jsonl',beams_npz=beams_arg)
            solver.isac.threshold_audit().to_csv(out/'p2_qos_thresholds.csv',index=False)
            save(out/'p2_model_mode.json',
                 {'schema':'p2-exact-penalty-sqp-v34',
                  'model_revision':'P2_EXACT_PENALTY_SQP',
                  'objective_mode':solver.objective_mode,
                  'formal_p2_objective':'E_PROP_ONLY',
                  'objective_formula':'E_prop(T; rho) via Exact Penalty Q_{mu_p}(rho, zeta) + SLSQP',
                  'fixed_beam_source':str(solver.plan.beams_npz),
                  'fixed_E_RF_J':float(solver.plan.E_RF_J),
                  'fixed_E_cpu_J':float(solver.plan.Ecpu),
                  'base_qos':{
                      'gamma_c_base_dB':solver.isac.gamma_c_base_dB,
                      'gamma_s_base_dB':solver.isac.gamma_s_base_dB,
                      'rule':'fixed beams W and active flags (c, a) from P1; hybrid exact-penalty transcription + independent original-constraint audit'
                  }})
            fb_base=solver.isac.evaluate(solver.geometry(rep),need_grad=False)
            aud=solver.audit(rep,fb_base)
            save(out/'baseline_sinr.json',aud)
            pd.DataFrame({
                'slot':np.arange(1,len(fb_base.gamma_c)+1),
                'time_s':solver.plan.times,
                'comm_active':fb_base.comm_active.astype(int),
                'sense_active':fb_base.sense_active.astype(int),
                'gamma_c':fb_base.gamma_c,
                'gamma_c_req':fb_base.gamma_c_req,
                'gamma_s':fb_base.gamma_s,
                'gamma_s_req':fb_base.gamma_s_req,
                'fixed_beam_power_W':solver.plan.p_rf_w,
            }).to_csv(out/'baseline_sinr.csv',index=False)
            print(f'[P2-SQP] fixed-beam baseline: E_prop={aud["E_prop_J"]:.3f} J, E_RF(fixed)={aud["E_RF_J"]:.3f} J, '
                  f'sinr_ok={fb_base.sinr_ok}, min_sinr_rel_margin={fb_base.min_sinr_rel_margin:.4f}, '
                  f'feasible={aud["feasible"]}',flush=True)
            if args.validate_only or not fb_base.sinr_ok:
                if not fb_base.sinr_ok:
                    print(f'[P2-SQP] baseline SINR is not feasible; saving audit and returning baseline.',flush=True)
                    save_trajectory(out,rep,cfg,'p2_final')
                    save(out/'p2_summary.json',{
                        'status':'BASELINE_SINR_INFEASIBLE',
                        'solver':'EXACT_PENALTY_SQP',
                        'accepted':0,
                        'baseline':aud,
                        'final':aud,
                        'objective_J':float(aud['E_prop_J']),
                        'p1_plan_used':str(plan_path),
                        'p1_beams_used':str(solver.plan.beams_npz),
                    })
                return 0
            Uf,result,final=solver.run(
                U,
                max_outer_iters=args.max_iterations,
                sqp_max_iter=args.sqp_max_iter,
                baseline_rep=rep,
                baseline_eval=fb_base,
            )
            save_trajectory(out,final,cfg,'p2_final')
            summary={k:v for k,v in result.items() if k!='history'}
            summary['model_revision']='P2_EXACT_PENALTY_SQP'
            summary['objective_mode']=solver.objective_mode
            summary['objective_formula']='E_prop(T; rho)'
            summary['p1_plan_used']=str(plan_path)
            summary['p1_beams_used']=str(solver.plan.beams_npz)
            if isinstance(summary.get('final'),dict):
                summary['objective_J']=float(summary['final']['E_prop_J'])
            save(out/'p2_summary.json',summary)
            pd.DataFrame(result.get('history',[])).to_csv(out/'p2_sqp_history.csv',index=False)
            from p2.visualization import generate_comparison_plots
            viz=generate_comparison_plots(out/'baseline_trajectory.csv',out/'p2_final_trajectory.csv',out,cfg,
                                          reference_csv=args.reference_trajectory)
            print('[P2-SQP] comparison plots generated; max 3D trajectory deviation='
                  f'{viz["max_3d_position_deviation_m"]:.3f} m, '
                  f'max altitude change={viz["max_abs_altitude_change_m"]:.3f} m, '
                  f'max speed change={viz["max_abs_speed_change_m_s"]:.3f} m/s',flush=True)
            print(f'[P2-SQP] status={result["status"]} accepted={result["accepted"]} '
                  f'Eprop={final.Eprop:.6f}J ERF={result["final"]["E_RF_J"]:.6f}J '
                  f'feasible={result["final"]["feasible"]}',flush=True)
            print(f'[P2-SQP] results saved to: {out}',flush=True)
            return 0

        if solver_kind in ('trust_region_sqp','sparse_sqp','sparse_sqp_v2'):
            if solver_kind=='sparse_sqp_v2':
                from p2.sparse_sqp_v2 import GridSQP as Solver
            elif solver_kind=='sparse_sqp':
                from p2.sparse_sqp import SparseSQP as Solver
            else:
                from p2.tr_sqp import TrustRegionSQP as Solver
            revision = 'P2_'+solver_kind.upper()
            tag = solver_kind.upper()
            solver=Solver(cfg,str(plan_path),progress_log=out/'p2_progress.jsonl',beams_npz=beams_arg)
            solver.isac.threshold_audit().to_csv(out/'p2_qos_thresholds.csv',index=False)
            save(out/'p2_model_mode.json',
                 {'schema':f'p2-{solver_kind}-v35',
                  'model_revision':revision,
                  'objective_mode':solver.objective_mode,
                  'formal_p2_objective':'E_PROP_ONLY',
                  'objective_formula':'E_prop(T; rho) via continuous-time co-state adjoint + SQP with penalty merit',
                  'fixed_beam_source':str(solver.plan.beams_npz),
                  'fixed_E_RF_J':float(solver.plan.E_RF_J),
                  'fixed_E_cpu_J':float(solver.plan.Ecpu),
                  'base_qos':{
                      'gamma_c_base_dB':solver.isac.gamma_c_base_dB,
                      'gamma_s_base_dB':solver.isac.gamma_s_base_dB,
                      'rule':'fixed beams W and active flags (c, a) from P1; continuous co-state adjoint + SQP + independent original-constraint audit'
                  }})
            fb_base=solver.isac.evaluate(solver.geometry(rep),need_grad=False)
            aud=solver.audit(rep,fb_base)
            save(out/'baseline_sinr.json',aud)
            pd.DataFrame({
                'slot':np.arange(1,len(fb_base.gamma_c)+1),
                'time_s':solver.plan.times,
                'comm_active':fb_base.comm_active.astype(int),
                'sense_active':fb_base.sense_active.astype(int),
                'gamma_c':fb_base.gamma_c,
                'gamma_c_req':fb_base.gamma_c_req,
                'gamma_s':fb_base.gamma_s,
                'gamma_s_req':fb_base.gamma_s_req,
                'fixed_beam_power_W':solver.plan.p_rf_w,
            }).to_csv(out/'baseline_sinr.csv',index=False)
            print(f'[P2-{tag}] fixed-beam baseline: E_prop={aud["E_prop_J"]:.3f} J, E_RF(fixed)={aud["E_RF_J"]:.3f} J, '
                  f'sinr_ok={fb_base.sinr_ok}, min_sinr_rel_margin={fb_base.min_sinr_rel_margin:.4f}, '
                  f'feasible={aud["feasible"]}',flush=True)
            if args.validate_only:
                return 0
            if not fb_base.sinr_ok:
                print(f'[P2-{tag}] baseline SINR infeasible (min_rel_margin={fb_base.min_sinr_rel_margin:.4f}); '
                      f'proceeding to optimize (restore feasibility + minimize E_prop).',flush=True)
            Uf,result,final=solver.run(
                U,
                max_outer_iters=args.max_iterations,
                sqp_max_iter=args.sqp_max_iter,
                baseline_rep=rep,
                baseline_eval=fb_base,
            )
            save_trajectory(out,final,cfg,'p2_final')
            summary={k:v for k,v in result.items() if k!='history'}
            summary['model_revision']=revision
            summary['objective_mode']=solver.objective_mode
            summary['objective_formula']='E_prop(T; rho)'
            summary['p1_plan_used']=str(plan_path)
            summary['p1_beams_used']=str(solver.plan.beams_npz)
            if isinstance(summary.get('final'),dict):
                summary['objective_J']=float(summary['final']['E_prop_J'])
            save(out/'p2_summary.json',summary)
            pd.DataFrame(result.get('history',[])).to_csv(out/'p2_sqp_history.csv',index=False)
            from p2.visualization import generate_comparison_plots
            viz=generate_comparison_plots(out/'baseline_trajectory.csv',out/'p2_final_trajectory.csv',out,cfg,
                                          reference_csv=args.reference_trajectory)
            print(f'[P2-{tag}] comparison plots generated; max 3D trajectory deviation='
                  f'{viz["max_3d_position_deviation_m"]:.3f} m, '
                  f'max altitude change={viz["max_abs_altitude_change_m"]:.3f} m, '
                  f'max speed change={viz["max_abs_speed_change_m_s"]:.3f} m/s',flush=True)
            print(f'[P2-{tag}] status={result["status"]} accepted={result["accepted"]} '
                  f'Eprop={final.Eprop:.6f}J ERF={result["final"]["E_RF_J"]:.6f}J '
                  f'feasible={result["final"]["feasible"]}',flush=True)
            print(f'[P2-{tag}] results saved to: {out}',flush=True)
            return 0

        from p2.optimizer import P2
        solver=P2(cfg,str(plan_path),progress_log=out/'p2_progress.jsonl',beams_npz=beams_arg)
        solver.isac.threshold_audit().to_csv(out/'p2_qos_thresholds.csv',index=False)
        save(out/'p2_model_mode.json',
             {'schema':'p2-fixed-beam-pure-propulsion-v32',
              'model_revision':'P2_FIXED_BEAM_PURE_PROPULSION',
              'objective_mode':solver.objective_mode,
              'formal_p2_objective':'E_PROP_ONLY',
              'objective_formula':'E_prop(T; rho)',
              'fixed_beam_source':str(solver.plan.beams_npz),
              'fixed_E_RF_J':float(solver.plan.E_RF_J),
              'fixed_E_cpu_J':float(solver.plan.Ecpu),
              'base_qos':{
                  'gamma_c_base_dB':solver.isac.gamma_c_base_dB,
                  'gamma_s_base_dB':solver.isac.gamma_s_base_dB,
                  'rule':'fixed beams W from P1; explicit analytic SINR path constraints gamma_c >= gamma_c_base, gamma_s >= gamma_s_base'
              },
              'fixed_in_p2':['P1 actual service plan','P1 complex precoding matrix W','UAV local-computing plan','RF energy E_RF'],
              'hierarchical_coarse_to_fine':{
                  'enabled':bool(cfg['p2'].get('hierarchical_coarse_to_fine_enabled',False)),
                  'coarse_control_groups':int(cfg['p2'].get('coarse_control_groups',cfg['p2']['M'])),
                  'fine_control_groups':int(cfg['p2'].get('fine_control_groups',cfg['p2']['M'])),
                  'physical_control_intervals':int(cfg['p2']['M']),
                  'coarse_max_iter':int(cfg['p2'].get('coarse_max_iter',0))
              }})
        fb_base=solver.isac.evaluate(solver.geometry(rep),need_grad=False)
        aud=solver.audit(rep,fb_base)
        save(out/'baseline_sinr.json',aud)
        pd.DataFrame({
            'slot':np.arange(1,len(fb_base.gamma_c)+1),
            'time_s':solver.plan.times,
            'comm_active':fb_base.comm_active.astype(int),
            'sense_active':fb_base.sense_active.astype(int),
            'gamma_c':fb_base.gamma_c,
            'gamma_c_req':fb_base.gamma_c_req,
            'gamma_s':fb_base.gamma_s,
            'gamma_s_req':fb_base.gamma_s_req,
            'fixed_beam_power_W':solver.plan.p_rf_w,
        }).to_csv(out/'baseline_sinr.csv',index=False)
        print(f'[P2] fixed-beam baseline: E_prop={aud["E_prop_J"]:.3f} J, E_RF(fixed)={aud["E_RF_J"]:.3f} J, '
              f'sinr_ok={fb_base.sinr_ok}, min_sinr_rel_margin={fb_base.min_sinr_rel_margin:.4f}, '
              f'feasible={aud["feasible"]}',flush=True)
        if args.validate_only or not fb_base.sinr_ok:
            print(f'[P2] validation complete: check {out / "baseline_sinr.json"}')
            return 0
        true_repair=(bool(cfg['p2'].get('true_endpoint_repair_enabled',True))
                     and not args.disable_true_endpoint_repair)
        hierarchical=bool(cfg['p2'].get('hierarchical_coarse_to_fine_enabled',False))
        fine_groups=int(cfg['p2'].get('fine_control_groups',cfg['p2']['M']))
        if cfg['p2']['M']%fine_groups!=0:
            raise ValueError(f'P2 requires M={cfg["p2"]["M"]} divisible by fine_control_groups={fine_groups}')
        if hierarchical:
            groups=int(cfg['p2'].get('coarse_control_groups',36))
            coarse_iters=int(cfg['p2'].get('coarse_max_iter',8))
            if cfg['p2']['M']%groups!=0:
                raise ValueError(f'Hierarchical P2 requires M={cfg["p2"]["M"]} divisible by coarse_control_groups={groups}')
            if fine_groups%groups!=0:
                raise ValueError(f'fine_control_groups={fine_groups} must be divisible by coarse_control_groups={groups}')
            coarse_cfg=deepcopy(cfg)
            coarse_cfg['p2']['control_group_count']=cfg['p2'].get('v25_coarse_channel_groups',groups)
            if 'coarse_convergence_patience' in cfg['p2']:
                coarse_cfg['p2']['convergence_patience']=int(cfg['p2']['coarse_convergence_patience'])
            print(f'[P2] hierarchical coarse stage: {groups} optimization groups x '
                  f'{cfg["p2"]["M"]//groups} physical 1-s intervals/group, max_iter={coarse_iters}',flush=True)
            coarse_solver=P2(coarse_cfg,str(plan_path),progress_log=out/'p2_coarse_progress.jsonl',beams_npz=beams_arg)
            Uc,coarse_result,coarse_final=coarse_solver.run(
                U,coarse_iters,
                bool(cfg['p2'].get('coarse_skip_adjoint_check',True)) or args.skip_adjoint_check,
                False,
                restore_initial=not args.skip_initial_restoration,
                baseline_rep=rep,baseline_eval=fb_base,
                enable_true_repair=true_repair,
                lexicographic_reference_rep=rep,
                lexicographic_reference_source='P1_INPUT_BASELINE_TRUE_BEMT',
                initial_state_trust=incoming_trust)
            save_trajectory(out,coarse_final,cfg,'p2_coarse')
            pd.DataFrame(coarse_result.get('history',[])).to_csv(out/'p2_coarse_scp_history.csv',index=False)
            coarse_summary={k:v for k,v in coarse_result.items() if k!='history'}
            coarse_summary['control_groups']=groups
            coarse_summary['physical_control_intervals']=int(cfg['p2']['M'])
            coarse_summary['group_width_intervals']=int(cfg['p2']['M'])//groups
            coarse_summary['objective_J']=float(coarse_summary['final']['E_prop_J'])
            save(out/'p2_coarse_summary.json',coarse_summary)

            coarse_usable=bool(coarse_result.get('final',{}).get('feasible',False))
            if coarse_usable:
                fine_seed=Uc;fine_baseline=coarse_final;fine_restore=False
                print(f'[P2] coarse stage accepted={coarse_result.get("accepted",0)}; '
                      f'starting fine refinement with {fine_groups} optimization groups '
                      f'on the same {cfg["p2"]["M"]}-interval physical grid',flush=True)
            else:
                fine_seed=U;fine_baseline=rep;fine_restore=not args.skip_initial_restoration
                print('[P2] coarse final audit not feasible; falling back to original seed for fine stage',flush=True)

            fine_cfg=deepcopy(cfg)
            if fine_groups < int(cfg['p2']['M']):
                fine_cfg['p2']['control_group_count']=cfg['p2'].get('v25_fine_channel_groups',fine_groups)
            else:
                fine_cfg['p2'].pop('control_group_count',None)
            solver=P2(fine_cfg,str(plan_path),progress_log=out/'p2_progress.jsonl',beams_npz=beams_arg)
            fine_eval=solver.isac.evaluate(solver.geometry(fine_baseline),need_grad=False)
            Uf,fine_result,final=solver.run(
                fine_seed,args.max_iterations,args.skip_adjoint_check,args.enable_tail_fd,
                restore_initial=fine_restore,
                baseline_rep=fine_baseline,baseline_eval=fine_eval,
                enable_true_repair=true_repair,
                lexicographic_reference_rep=rep,
                lexicographic_reference_source='P1_INPUT_BASELINE_TRUE_BEMT',
                initial_state_trust=transferable(cfg['p2'],coarse_result) if coarse_usable else None)
            coarse_hist=[]
            for row in coarse_result.get('history',[]):
                rr=dict(row);rr['resolution_stage']=f'COARSE_{groups}';rr['stage_local_iter']=rr.get('iter')
                coarse_hist.append(rr)
            fine_hist=[]
            for row in fine_result.get('history',[]):
                rr=dict(row);rr['resolution_stage']=f'FINE_{fine_groups}';rr['stage_local_iter']=rr.get('iter')
                fine_hist.append(rr)
            result=dict(fine_result)
            result['v27_coarse_state_trust']=coarse_result.get('algorithm',{}).get('v27_final_state_trust')
            result['v27_coarse_initial_state_trust']=coarse_result.get('algorithm',{}).get('v27_initial_state_trust')
            result['v27_transfer_state_trust']=transferable(cfg['p2'],fine_result)
            result['baseline']=aud
            result['history']=coarse_hist+fine_hist
            result['accepted']=int(coarse_result.get('accepted',0))+int(fine_result.get('accepted',0))
            result['coarse_accepted']=int(coarse_result.get('accepted',0))
            result['fine_accepted']=int(fine_result.get('accepted',0))
            result['initial_restoration']=coarse_result.get('restoration')
            result['fine_restoration']=fine_result.get('restoration')
            result['restoration']=coarse_result.get('restoration')
            result['hierarchical']={
                'enabled':True,'coarse_control_groups':groups,'fine_control_groups':fine_groups,
                'coarse_channel_groups':cfg['p2'].get('v25_coarse_channel_groups',[groups]*4),
                'fine_channel_groups':cfg['p2'].get('v25_fine_channel_groups',[fine_groups]*4),
                'physical_control_intervals':int(cfg['p2']['M']),
                'coarse_group_width_physical_intervals':int(cfg['p2']['M'])//groups,
                'fine_group_width_physical_intervals':int(cfg['p2']['M'])//fine_groups,
                'coarse_max_iter':coarse_iters,'fine_max_iter':int(args.max_iterations if args.max_iterations is not None else cfg['p2']['max_iter']),
                'coarse_status':coarse_result.get('status'),'fine_status':fine_result.get('status'),
                'coarse_feasible':coarse_usable,
                'coarse_parameterization':'grouped scaled control increments on common 180x1s TRUE-BEMT grid',
                'fine_parameterization':('full 180-group correction space' if fine_groups==int(cfg['p2']['M'])
                                         else f'{fine_groups}-group correction space on common 180x1s grid')
            }
            result.setdefault('algorithm',{}).update({
                'hierarchical_coarse_to_fine_enabled':True,
                'coarse_control_groups':groups,
                'fine_control_groups':fine_groups,
                'physical_control_intervals':int(cfg['p2']['M']),
                'coarse_accepted_steps':int(coarse_result.get('accepted',0)),
                'fine_accepted_steps':int(fine_result.get('accepted',0))
            })
        else:
            if fine_groups < int(cfg['p2']['M']):
                solve_cfg=deepcopy(cfg)
                solve_cfg['p2']['control_group_count']=fine_groups
                solver=P2(solve_cfg,str(plan_path),progress_log=out/'p2_progress.jsonl',beams_npz=beams_arg)
                print(f'[P2] single-stage grouped optimization: {fine_groups} optimization groups x '
                      f'{cfg["p2"]["M"]//fine_groups} physical 1-s intervals/group',flush=True)
            else:
                print(f'[P2] single-stage full optimization: {fine_groups} independent 1-s control groups',flush=True)
            Uf,result,final=solver.run(U,args.max_iterations,args.skip_adjoint_check,
                                      args.enable_tail_fd,
                                      restore_initial=not args.skip_initial_restoration,
                                      baseline_rep=rep,baseline_eval=fb_base,
                                      enable_true_repair=true_repair,initial_state_trust=incoming_trust)
            result.setdefault('algorithm',{}).update({
                'hierarchical_coarse_to_fine_enabled':False,
                'fine_control_groups':fine_groups,
                'physical_control_intervals':int(cfg['p2']['M']),
                'fine_group_width_physical_intervals':int(cfg['p2']['M'])//fine_groups,
            })
        save_trajectory(out,final,cfg,'p2_final')
        summary={k:v for k,v in result.items() if k!='history'}
        summary['model_revision']='P2_FIXED_BEAM_PURE_PROPULSION'
        summary['objective_mode']=solver.objective_mode
        summary['objective_formula']='E_prop(T; rho)'
        summary['p1_plan_used']=str(plan_path)
        summary['p1_beams_used']=str(solver.plan.beams_npz)
        if isinstance(summary.get('final'),dict):
            summary['objective_J']=float(summary['final']['E_prop_J'])
        save(out/'p2_summary.json',summary)
        from p2.visualization import generate_comparison_plots
        viz=generate_comparison_plots(out/'baseline_trajectory.csv',out/'p2_final_trajectory.csv',out,cfg,
                                      reference_csv=args.reference_trajectory)
        print('[P2] comparison plots generated; max 3D trajectory deviation='
              f'{viz["max_3d_position_deviation_m"]:.3f} m, '
              f'max altitude change={viz["max_abs_altitude_change_m"]:.3f} m, '
              f'max speed change={viz["max_abs_speed_change_m_s"]:.3f} m/s',flush=True)
        if 'restoration' in result:save(out/'endpoint_restoration.json',result['restoration'])
        pd.DataFrame(result['history']).to_csv(out/'p2_scp_history.csv',index=False)
        print(f'[P2] status={result["status"]} accepted={result["accepted"]} '
              f'Eprop={final.Eprop:.6f}J ERF={result["final"]["E_RF_J"]:.6f}J '
              f'objective={solver.objective_mode} physical feasible={result["final"]["feasible"]}')
        print(f'[P2] results saved to: {out}',flush=True)
        return 0
    except KeyboardInterrupt:
        record={'status':'INTERRUPTED','message':'Stopped by user; partial stage logs preserved in p2_progress.jsonl'}
        save(out/'interrupted_report.json',record)
        print(f'[P2] Interrupted: progress log retained in {out / "p2_progress.jsonl"}',flush=True)
        return 130
    except Exception as exc:
        record={'status':'ERROR','error_type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()}
        save(out/'error_report.json',record)
        print(record['traceback'],file=sys.stderr)
        print(f'[P2] error report: {out / "error_report.json"}',file=sys.stderr)
        return 1

if __name__=='__main__':raise SystemExit(main())
