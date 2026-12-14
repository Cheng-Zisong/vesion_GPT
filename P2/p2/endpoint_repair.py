"""Nonlinear-candidate endpoint repair, adapted from MATLAB R113 TRUE repair.

Re-linearizes at the *actual* candidate, not the old incumbent.  The repair
QP is a minimum-norm scaled-control change, with conservative affine flight
rows and exact linear rotor-square bounds.  Final acceptance MUST be decided
by a fresh TRUE-BEMT 0.05 s replay and a complete ISAC recourse audit.

Unlike R113's 192-dimensional control vector, this code always retains the
full Mx4 original control matrix.
"""
from __future__ import annotations
import numpy as np
from .flight import MIX

try:
    import cvxpy as cp
except ImportError:
    cp = None
from .clarabel_direct import solve_repair_qp_clarabel, clarabel as _clarabel_mod


def endpoint_repair_trigger_mode(candidate, cfg):
    """Return the bounded TRUE-endpoint-repair regime, or None.

    v15 removes the brittle 3.5 m cliff observed in the v14 root-cause run.
    Small defects use the legacy STANDARD repair; moderate defects use the
    legacy EXTENDED_GUARDED regime; larger-but-still-local endpoint defects use
    ROBUST_DAMPED repair with repeated TRUE re-linearization and damping.
    When ``repair_terminal_speed_enabled`` is true, bounded terminal-speed
    overshoots can also enter repair (mode ``TERMINAL_SPEED`` when position
    already meets ``endpoint_tol_m``).
    Truly large departures are *not* repaired locally; the outer SCP must shrink
    its trust region and rebuild the QP direction.
    """
    p2=cfg['p2']; f=cfg['flight']; s=candidate.stats
    e=float(s['terminal_pos_error'])
    v=float(s['terminal_speed'])
    vmax=float(f['terminal_speed_max'])
    limit=float(p2.get('repair_max_trigger_error_m',3.0))
    extended=float(p2.get('repair_extended_trigger_error_m',3.5))
    robust=float(p2.get('repair_robust_trigger_error_m',8.0))
    allow_speed=bool(p2.get('repair_terminal_speed_enabled',False))
    speed_overshoot_limit=float(p2.get('repair_max_speed_overshoot_m_s',max(0.25,2.0*vmax)))
    if not np.isfinite(e) or not np.isfinite(v):
        return None
    if allow_speed and v > vmax + 1e-8 and (v - vmax) > speed_overshoot_limit:
        return None
    if e<=float(p2['endpoint_tol_m']):
        if allow_speed and v > vmax + 1e-8:
            return 'TERMINAL_SPEED'
        return None
    if e<=limit:
        return 'STANDARD'
    if (p2.get('repair_extended_trigger_enabled',True)
            and limit<extended and e<=extended):
        return 'EXTENDED_GUARDED'
    if (p2.get('repair_robust_damped_enabled',True)
            and extended<e<=robust):
        return 'ROBUST_DAMPED'
    return None


def endpoint_repair_eligible(candidate, incumbent_E, cfg, require_prop_improvement=True):
    """Endpoint failure eligible for local TRUE repair.

    The legacy propulsion-only path required propulsion improvement before
    repair. The formal joint-objective path disables only that prefilter; the
    repaired candidate is still accepted solely after a fresh TRUE-BEMT + SOCP
    physical-objective audit.
    """
    p2=cfg['p2']; f=cfg['flight']; s=candidate.stats
    allow_speed=bool(p2.get('repair_terminal_speed_enabled',False))
    vmax=float(f['terminal_speed_max'])
    speed_margin=(float(p2.get('repair_max_speed_overshoot_m_s',max(0.25,2.0*vmax)))
                  if allow_speed else 1e-8)
    return bool(
        p2.get('true_endpoint_repair_enabled',True)
        and endpoint_repair_trigger_mode(candidate,cfg) is not None
        and ((not require_prop_improvement) or incumbent_E - candidate.Eprop >= p2['epsilon_prop_J'])
        and np.isfinite(candidate.Eprop)
        and np.isfinite(s['terminal_speed'])
        and s['terminal_speed'] <= vmax + speed_margin
        and s['alt_min'] >= f['Hmin']-1e-8
        and s['roll_abs_max'] <= f['phi_max']+1e-8
        and s['pitch_abs_max'] <= f['theta_max']+1e-8
        and s['rotor_min'] >= -1e-8
        and s['rotor_max'] <= f['omega_max']+1e-8
    )


def predict_min_norm_scaled_step(replay, cfg, scales):
    """Affine prediction for numerical preconditioning.

    Includes velocity excess when ``repair_terminal_speed_enabled`` or
    ``terminal_speed_soc_enabled`` is active so speed-only repairs do not
    collapse the initial numerical trust guess to ~0.
    """
    n=len(replay.controls)
    ctrl_scale=np.repeat(scales,n)
    jac=replay.terminal_J[:3] * ctrl_scale[None,:]
    err=np.asarray(replay.boundary[-1,:3])-np.asarray(cfg['scenario']['qe'])
    p2=cfg['p2']; f=cfg['flight']
    if bool(p2.get('repair_terminal_speed_enabled',False)) or bool(p2.get('terminal_speed_soc_enabled',False)):
        vel=np.asarray(replay.boundary[-1,3:6],float)
        vnorm=float(np.linalg.norm(vel))
        speed_ball=float(p2.get('repair_speed_inner_factor',0.90))*float(f['terminal_speed_max'])
        if vnorm > speed_ball and vnorm > 1e-12:
            v_err=vel*(1.0 - 0.95*speed_ball/vnorm)
            jac_v=replay.terminal_J[3:6] * ctrl_scale[None,:]
            jac_full=np.vstack([jac,jac_v])
            err_full=np.concatenate([err,v_err])
            gram=jac_full@jac_full.T
            ridge=max(1e-12,1e-13*float(np.trace(gram)))
            z=-jac_full.T@np.linalg.solve(gram+ridge*np.eye(6),err_full)
            return z, float(np.linalg.norm(err))
    gram=jac@jac.T
    ridge=max(1e-12,1e-13*float(np.trace(gram)))
    z=-jac.T@np.linalg.solve(gram+ridge*np.eye(3),err)
    return z, float(np.linalg.norm(err))


def solve_true_endpoint_repair_qp(replay, cfg, scales, incumbent_E, max_scaled_change,
                                  event_callback=None, adjoint_rows=None,
                                  altitude_reference=None, altitude_lock_tolerance_m=None,
                                  enforce_propulsion_improvement=True,
                                  state_trust_reference_geometry=None,
                                  state_trust_position_m=None,
                                  state_trust_inner_factor=1.0,
                                  isac_rows=None,
                                  isac_rhs=None):
    """Solve one R113-style minimum-norm, candidate-local endpoint QP.

    The numeric variable is y, with scaled-control change z=radius*y and
    physical control change dU=control_scale*z.  Radius is conditioned from
    the local least-norm solution to avoid tiny 1e-8 steps disappearing in
    the full-grid QP solver's feasibility tolerance.
    """
    if cp is None:
        return None,{'status':'CVXPY_UNAVAILABLE'}
    p2=cfg['p2']; f=cfg['flight']
    U=np.asarray(replay.controls,float)
    M=len(U); n=4*M
    if replay.terminal_J is None or replay.path_J is None or replay.terminal_J.shape!=(13,n):
        return None,{'status':'MISSING_CANDIDATE_STATE_JACOBIAN'}
    scales=np.asarray(scales,float)
    ctrl_scale=np.repeat(scales,M)
    jterm=np.asarray(replay.terminal_J,float)*ctrl_scale[None,:]
    # The authoritative cost and position rows can be supplied by the fresh
    # discrete reverse adjoint at THIS physical candidate.  The remaining
    # three velocity rows use forward RK4 variational sensitivities.
    if adjoint_rows is not None:
        adjoint_rows=np.asarray(adjoint_rows,float)
        if adjoint_rows.shape!=(4,n) or not np.all(np.isfinite(adjoint_rows)):
            return None,{'status':'INVALID_FRESH_CANDIDATE_ADJOINT'}
        jterm[12]=adjoint_rows[0]*ctrl_scale
        jterm[:3]=adjoint_rows[1:4]*ctrl_scale[None,:]
    q_err=np.asarray(replay.boundary[-1,:3],float)-np.asarray(cfg['scenario']['qe'],float)
    vel=np.asarray(replay.boundary[-1,3:6],float)
    target=float(p2.get('repair_target_position_m',0.015))
    tol=float(p2['endpoint_tol_m'])
    acceptance_target=float(p2.get('repair_accept_position_m',0.025))
    if not 0<target<=acceptance_target<tol:
        return None,{'status':'INVALID_REPAIR_INTERIOR_TARGET'}
    if not np.all(np.isfinite(jterm)):
        return None,{'status':'NONFINITE_CANDIDATE_JACOBIAN'}
    try:
        guess,_=predict_min_norm_scaled_step(replay,cfg,scales)
    except (np.linalg.LinAlgError,ValueError) as exc:
        return None,{'status':'REPAIR_PRECONDITIONER_FAILED','error':str(exc)}
    guess_inf=float(np.max(np.abs(guess)))
    trust=float(max_scaled_change)
    if not np.isfinite(trust) or trust<=0:
        return None,{'status':'INVALID_REPAIR_TRUST'}
    numerical_radius=min(trust,max(float(p2.get('repair_numeric_radius_floor',1e-10)),
                                   float(p2.get('repair_numeric_radius_factor',10.0))*guess_inf))
    # A stronger radius is still available in later trials, but never above
    # the physical-scaled trust cap.
    max_qp_tries=int(p2.get('repair_qp_trials',3))
    steps=[]
    for attempt in range(max_qp_tries):
        radius=min(trust,numerical_radius*float(p2.get('repair_qp_radius_growth',4.0))**attempt)
        component_target=target/np.sqrt(3.)
        use_soc_speed=bool(p2.get('terminal_speed_soc_enabled',False))
        speed_ball=float(p2.get('repair_speed_inner_factor',0.90))*float(f['terminal_speed_max'])
        speed_target=speed_ball/np.sqrt(3.)

        # v17 trust-consistent repair with exact reachability pruning (|y|_inf <= 1).
        state_trust_rows=0
        state_trust_A=[];state_trust_b=[]
        if state_trust_position_m is not None and state_trust_reference_geometry is not None:
            tube=np.broadcast_to(np.asarray(state_trust_position_m,float),(3,))*float(state_trust_inner_factor)
            ref=np.asarray(state_trust_reference_geometry,float)
            Ggeo=getattr(replay,'G',None)
            if (np.any(tube<=0) or Ggeo is None or np.ndim(Ggeo)!=3 or
                    ref.ndim!=2 or ref.shape[1]<3 or len(ref)!=len(Ggeo)):
                return None,{'status':'INVALID_REPAIR_STATE_TRUST_REFERENCE'}
            stride=max(1,int(round(M/len(Ggeo))))
            idx=np.arange(len(Ggeo))*stride
            if int(idx[-1])>=len(replay.boundary):
                return None,{'status':'INVALID_REPAIR_STATE_TRUST_GRID'}
            current=np.asarray(replay.boundary[idx,:3],float)
            offset=current-ref[:,:3]
            if not np.all(np.isfinite(offset)):
                return None,{'status':'NONFINITE_REPAIR_STATE_TRUST_OFFSET'}
            for ns in range(len(Ggeo)):
                for kk in range(3):
                    row=np.asarray(Ggeo[ns,kk],float)*ctrl_scale
                    reach=radius*float(np.sum(np.abs(row)))
                    slack_hi=float(tube[kk]-offset[ns,kk])
                    slack_lo=float(tube[kk]+offset[ns,kk])
                    if slack_hi<=reach+1e-7 or slack_lo<=reach+1e-7:
                        r_scaled=radius*row
                        norm=max(float(np.linalg.norm(r_scaled)),1.0)
                        rn=r_scaled/norm
                        if slack_hi<=reach+1e-7:
                            state_trust_A.append(rn);state_trust_b.append(slack_hi/norm)
                            state_trust_rows+=1
                        if slack_lo<=reach+1e-7:
                            state_trust_A.append(-rn);state_trust_b.append(slack_lo/norm)
                            state_trust_rows+=1
        energy_row=radius*jterm[12]
        energy_rhs=float(incumbent_E-float(p2['epsilon_prop_J'])-replay.Eprop)
        path_rows=[];path_rhs=[]
        path0=replay.boundary[1:]
        pjac=replay.path_J[1:]
        def add_row(row,slack):
            row=np.asarray(row,float)
            reach=radius*float(np.sum(np.abs(row)))
            if slack<=reach+1e-7:
                norm=max(float(np.linalg.norm(radius*row)),1.0)
                path_rows.append(radius*row/norm)
                path_rhs.append(float(slack)/norm)
        hmin_guard=float(f['Hmin'])+float(p2.get('path_hmin_guard_margin_m',0.0))
        for m in range(M):
            h,ph,th=path0[m,[2,6,7]]
            Jp=pjac[m]*ctrl_scale[None,:]
            add_row(-Jp[0],h-hmin_guard)
            if altitude_lock_tolerance_m is not None:
                ref=np.asarray(altitude_reference,float) if altitude_reference is not None else None
                if ref is None or ref.shape!=(M+1,):
                    return None,{'status':'INVALID_ALTITUDE_LOCK_REFERENCE'}
                tol_alt=float(altitude_lock_tolerance_m)
                zref=float(ref[m+1])
                add_row(Jp[0],zref+tol_alt-h)
                add_row(-Jp[0],h-(zref-tol_alt))
            add_row(Jp[1],f['phi_max']-ph)
            add_row(-Jp[1],f['phi_max']+ph)
            add_row(Jp[2],f['theta_max']-th)
            add_row(-Jp[2],f['theta_max']+th)
        if isac_rows is not None and isac_rhs is not None:
            for r_phys,ub_w in zip(isac_rows,isac_rhs):
                add_row(np.asarray(r_phys,float)*ctrl_scale,float(ub_w))

        use_direct=bool(p2.get('use_direct_clarabel',True)) and (_clarabel_mod is not None)
        statuses=[]
        solver_used=None
        y_val=None
        cvx_problem=None
        y_var=None
        for solver_name in p2.get('repair_solver_order',['CLARABEL','OSQP']):
            if use_soc_speed and solver_name=='OSQP':
                statuses.append('OSQP:SKIPPED_NO_SOC')
                continue
            try:
                if solver_name=='CLARABEL' and use_direct:
                    y_direct,st_direct=solve_repair_qp_clarabel(
                        n=n,M=M,U=U,ctrl_scale=ctrl_scale,MIX=MIX,
                        omega_max_sq=float(f['omega_max'])**2,radius=radius,
                        q_err=q_err,vel=vel,jterm=jterm,
                        component_target=component_target,
                        use_soc_speed=use_soc_speed,speed_ball=speed_ball,speed_target=speed_target,
                        state_trust_rows_A=state_trust_A,state_trust_rows_b=state_trust_b,
                        enforce_propulsion_improvement=enforce_propulsion_improvement,
                        energy_row=energy_row,energy_rhs=energy_rhs,
                        path_rows=path_rows,path_rhs=path_rhs,
                        max_iter=int(p2.get('repair_solver_max_iter',300)),
                        tol_feas=1e-8,tol_gap_abs=1e-8,
                    )
                    statuses.append(f'CLARABEL_DIRECT:{st_direct}')
                    if y_direct is not None:
                        y_val=y_direct
                        solver_used='CLARABEL'
                        break
                    continue
                if cvx_problem is None:
                    if cp is None:
                        statuses.append(f'{solver_name}:CVXPY_UNAVAILABLE')
                        continue
                    y_var=cp.Variable(n)
                    delta=radius*cp.multiply(ctrl_scale,y_var)
                    blocks=[U[:,j]+delta[j*M:(j+1)*M] for j in range(4)]
                    next_controls=cp.vstack(blocks)
                    rotor2=MIX@next_controls
                    q_prediction=q_err+radius*(jterm[:3]@y_var)
                    v_prediction=vel+radius*(jterm[3:6]@y_var)
                    cons=[cp.abs(y_var)<=1,
                          cp.abs(q_prediction)<=component_target,
                          (cp.norm2(v_prediction)<=speed_ball if use_soc_speed else cp.abs(v_prediction)<=speed_target),
                          rotor2/(f['omega_max']**2)>=0,
                          rotor2/(f['omega_max']**2)<=1]
                    if state_trust_A:
                        cons.append(np.vstack(state_trust_A)@y_var<=np.asarray(state_trust_b))
                    if enforce_propulsion_improvement:
                        cons.append(energy_row@y_var<=energy_rhs)
                    if path_rows:
                        cons.append(np.vstack(path_rows)@y_var<=np.asarray(path_rhs))
                    cvx_problem=cp.Problem(cp.Minimize(0.5*cp.sum_squares(y_var)),cons)
                if solver_name=='CLARABEL':
                    cvx_problem.solve(solver=cp.CLARABEL,verbose=False,warm_start=True,
                                      tol_feas=1e-8,tol_gap_abs=1e-8,
                                      max_iter=int(p2.get('repair_solver_max_iter',300)))
                elif solver_name=='OSQP':
                    cvx_problem.solve(solver=cp.OSQP,verbose=False,warm_start=True,
                                      eps_abs=1e-7,eps_rel=1e-7,
                                      max_iter=int(p2.get('repair_osqp_max_iter',20000)))
                else:
                    continue
                statuses.append(f'{solver_name}:{cvx_problem.status}')
                if cvx_problem.status in (cp.OPTIMAL,cp.OPTIMAL_INACCURATE) and y_var.value is not None:
                    y_val=np.asarray(y_var.value,float).reshape(-1)
                    solver_used=solver_name
                    break
            except Exception as exc:
                statuses.append(f'{solver_name}:{type(exc).__name__}:{str(exc)[:130]}')
        info={'status':' | '.join(statuses),'radius':radius,'attempt':attempt+1,
              'constraint_rows':len(path_rows),'state_trust_constraint_rows':state_trust_rows,
              'guess_scaled_inf':guess_inf}
        if solver_used is None or y_val is None:
            steps.append(info)
            if event_callback:event_callback({'stage':'endpoint_repair_qp_retry',**info})
            continue
        yd=np.asarray(y_val,float).reshape(-1)
        zz=radius*yd
        dU=(ctrl_scale*zz).reshape(4,M).T
        Unew=U+dU
        qpred=q_err+jterm[:3]@zz
        vpred=vel+jterm[3:6]@zz
        omega_sq=Unew@MIX.T
        rpos=float(np.linalg.norm(qpred))
        rspeed=float(np.linalg.norm(vpred))
        speed_res=(max(0,rspeed-speed_ball) if use_soc_speed else max(0,float(np.max(np.abs(vpred)))-speed_target))
        violations=[max(0,float(np.max(np.abs(qpred)))-component_target),
                    speed_res,
                    max(0,-float(omega_sq.min())),
                    max(0,float(omega_sq.max())-f['omega_max']**2),
                    max(0,float(np.max(np.abs(zz)))-radius)]
        if path_rows:
            violations.append(max(0,float(np.max(np.vstack(path_rows)@yd-np.asarray(path_rhs)))))
        e_pred=float(replay.Eprop+jterm[12]@zz)
        if enforce_propulsion_improvement and e_pred>incumbent_E-float(p2['epsilon_prop_J']):
            violations.append(e_pred-(incumbent_E-float(p2['epsilon_prop_J'])))
        residual=max(violations)
        info.update({'solver':solver_used,'predicted_position_m':rpos,
                     'predicted_speed_m_s':rspeed,
                     'repair_scaled_step_inf':float(np.max(np.abs(zz))),
                     'linear_violation':residual})
        if (not np.all(np.isfinite(dU)) or
            residual>float(p2.get('repair_linear_feas_tol',1e-4)) or
            rpos>target+1e-4):
            info['status']='REJECTED_LINEAR_RESIDUAL'
            steps.append(info)
            if event_callback:event_callback({'stage':'endpoint_repair_qp_retry',**info})
            continue
        info['status']='REPAIR_QP_OK'
        info['solver_history']=statuses
        return dU,info
    return None,{'status':'REPAIR_QP_FAILED','attempts':steps}
