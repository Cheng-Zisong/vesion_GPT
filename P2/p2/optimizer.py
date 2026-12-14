from __future__ import annotations
import time
import json
from pathlib import Path
import numpy as np
from .flight import Integrator,Replay,MIX,mixer
from .fixed_beam import FixedP1WithBeams,FixedBeamISAC,FixedBeamEval
from .trust_axes import initial_axes, normalized_defects, update_axes
from .clarabel_direct import solve_main_qp_clarabel, clarabel as _clarabel_mod

try:import cvxpy as cp
except ImportError:cp=None

class P2:
    def __init__(self,cfg,p1file,progress_log=None,beams_npz=None):
        self.cfg=cfg;self.integ=Integrator(cfg)
        self.plan=FixedP1WithBeams(p1file,cfg,beams_npz=beams_npz)
        self.isac=FixedBeamISAC(cfg,self.plan)
        self.M=cfg['p2']['M'];self.scales=np.array(cfg['p2']['scales']);self.D=np.repeat(1/self.scales,self.M)
        self.Emax=cfg['scenario']['Emax'];self.delta=cfg['scenario']['delta']
        p2cfg=cfg['p2']
        self.Pmax=float(cfg['isac']['Pmax'])
        # Paper 20 (V32): P2 freezes W and minimizes pure BEMT propulsion energy E_prop(T).
        self._objective_mode_name='PROPULSION'
        self.history=[]
        self.altitude_lock_tolerance_m=None
        self.altitude_reference_boundary=None
        self.altitude_reference_fine=None
        self.state_trust_position_m=float(
            p2cfg.get('state_trust_initial_m',p2cfg.get('state_tube_position_m',1.0)))
        self.lexicographic_reference_geometry=None
        self.lexicographic_reference_source=None
        # Paper 20 Appendix A.3(1): per-slot 2nd-order SINR curvature protection
        # coefficients c_{n,r}^c and c_{n,r}^s (initialized to 0).
        n_slots=len(self.plan.times)
        self.sinr_c_curvature_coeff=np.zeros(n_slots,dtype=float)
        self.sinr_s_curvature_coeff=np.zeros(n_slots,dtype=float)
        self.sinr_c_curvature_obs=np.zeros(n_slots,dtype=int)
        self.sinr_s_curvature_obs=np.zeros(n_slots,dtype=int)
        self.progress_log=Path(progress_log) if progress_log is not None else None
        if self.progress_log is not None:
            self.progress_log.parent.mkdir(parents=True,exist_ok=True)
            self.progress_log.write_text('',encoding='utf-8')


    @property
    def objective_mode(self):
        return 'PROPULSION'

    def _objective_value_from_audit(self,audit):
        """Return the physical P2 objective: pure BEMT propulsion energy E_prop(T)."""
        return float(audit['E_prop_J'])

    def _objective_value(self,rep,fb_eval=None):
        return float(rep.Eprop)

    def _objective_gradient(self,Gprop):
        return np.asarray(Gprop,dtype=float).copy()

    def _objective_epsilon(self):
        return float(self.cfg['p2'].get('epsilon_prop_J',0.005))

    def _objective_drop_from_audit(self,incumbent_objective,audit):
        return float(incumbent_objective)-self._objective_value_from_audit(audit)

    def _event(self,event):
        event=dict(event)
        event.setdefault('timestamp',time.strftime('%Y-%m-%d %H:%M:%S'))
        stage=event.get('stage','event')
        pieces=[f'{k}={v}' for k,v in event.items() if k not in ('stage','timestamp')]
        print('[P2] '+stage+(' '+', '.join(pieces) if pieces else ''),flush=True)
        if self.progress_log is not None:
            with self.progress_log.open('a',encoding='utf-8') as fh:
                fh.write(json.dumps(event,ensure_ascii=False,default=str)+'\n')

    def geometry(self,rep):
        ix=np.rint(self.plan.times/self.cfg['p2']['dt_control']).astype(int)
        return np.column_stack((rep.boundary[ix,:3],rep.boundary[ix,6:9]))

    def set_altitude_lock(self, reference_rep, tolerance_m):
        """Enable diagnostic altitude locking relative to the original input path.

        This is NOT part of the paper P2 model.  It is an A/B diagnostic used to
        test whether the large altitude drift is actually needed for propulsion
        savings.  Physical acceptance uses the full 0.05-s trajectory, while the
        QP uses every configured control-boundary sensitivity.
        """
        tol=float(tolerance_m)
        if not np.isfinite(tol) or tol<=0:
            raise ValueError('altitude lock tolerance must be a positive finite number')
        if reference_rep is None or len(reference_rep.boundary)!=self.M+1:
            raise ValueError(f'altitude lock reference must contain M+1={self.M+1} control-boundary states')
        self.altitude_lock_tolerance_m=tol
        self.altitude_reference_boundary=np.asarray(reference_rep.boundary[:,2],float).copy()
        self.altitude_reference_fine=np.asarray(reference_rep.fine[:,2],float).copy()
        self._event({'stage':'altitude_lock_enabled','tolerance_m':tol,
                     'reference_boundary_points':len(self.altitude_reference_boundary),
                     'reference_fine_points':len(self.altitude_reference_fine)})

    def _altitude_lock_metrics(self, rep):
        tol_attr=getattr(self,'altitude_lock_tolerance_m',None)
        if tol_attr is None:
            return {'enabled':False,'ok':True,'tolerance_m':None,
                    'max_abs_boundary_deviation_m':0.0,'max_abs_fine_deviation_m':0.0}
        if (self.altitude_reference_boundary is None or self.altitude_reference_fine is None
                or len(rep.boundary)!=len(self.altitude_reference_boundary)
                or len(rep.fine)!=len(self.altitude_reference_fine)):
            return {'enabled':True,'ok':False,'tolerance_m':tol_attr,
                    'max_abs_boundary_deviation_m':float('inf'),
                    'max_abs_fine_deviation_m':float('inf')}
        db=float(np.max(np.abs(np.asarray(rep.boundary[:,2])-self.altitude_reference_boundary)))
        df=float(np.max(np.abs(np.asarray(rep.fine[:,2])-self.altitude_reference_fine)))
        tol=float(tol_attr)
        return {'enabled':True,'ok':bool(df<=tol+1e-8),'tolerance_m':tol,
                'max_abs_boundary_deviation_m':db,'max_abs_fine_deviation_m':df}

    def audit(self,rep,fb_eval:FixedBeamEval):
        f=self.cfg['flight'];s=rep.stats
        e_rf=float(self.plan.E_RF_J)
        total=float(rep.Eprop)+float(self.plan.Ecpu)+e_rf
        checks={'terminal_position':s['terminal_pos_error']<=self.cfg['p2']['endpoint_tol_m'],
                'terminal_speed':s['terminal_speed']<=f['terminal_speed_max']+1e-8,
                'minimum_altitude':s['alt_min']>=f['Hmin']-1e-8,
                'roll':s['roll_abs_max']<=f['phi_max']+1e-8,
                'pitch':s['pitch_abs_max']<=f['theta_max']+1e-8,
                'rotor':s['rotor_max']<=f['omega_max']+1e-8,
                'sinr_comm':bool(fb_eval.comm_ok),
                'sinr_sense':bool(fb_eval.sense_ok),
                'total_energy':total<=self.Emax+1e-6}
        lock=self._altitude_lock_metrics(rep)
        if lock['enabled']:
            checks['altitude_lock']=bool(lock['ok'])
        return {'feasible':all(checks.values()),'checks':checks,
                'E_prop_J':float(rep.Eprop),'E_cpu_J':float(self.plan.Ecpu),
                'E_RF_J':e_rf,'E_total_J':total,
                'min_comm_sinr_margin':float(fb_eval.min_comm_margin),
                'min_sense_sinr_margin':float(fb_eval.min_sense_margin),
                'min_comm_rel_margin':float(fb_eval.min_comm_rel_margin),
                'min_sense_rel_margin':float(fb_eval.min_sense_rel_margin),
                'min_sinr_rel_margin':float(fb_eval.min_sinr_rel_margin),
                'comm_ok':bool(fb_eval.comm_ok),
                'sense_ok':bool(fb_eval.sense_ok),
                'sinr_ok':bool(fb_eval.sinr_ok),
                'terminal_pos_error_m':s['terminal_pos_error'],
                'terminal_speed_m_s':s['terminal_speed'],'flight_stats':s,
                'altitude_lock':lock}

    def _sinr_curvature_terms(self,fb_eval:FixedBeamEval,trust:float):
        """Return per-slot 2nd-order SINR curvature protection coefficients (Appendix A.3(1))."""
        p2=self.cfg['p2']
        n=len(fb_eval.gamma_c)
        if not bool(p2.get('sinr_curvature_enabled',p2.get('active_isac_curvature_enabled',True))):
            z=np.zeros(n,float)
            return z,z
        cc=np.asarray(getattr(self,'sinr_c_curvature_coeff',np.zeros(n)),float).copy()
        cs=np.asarray(getattr(self,'sinr_s_curvature_coeff',np.zeros(n)),float).copy()
        if cc.shape!=(n,): cc=np.zeros(n,float)
        if cs.shape!=(n,): cs=np.zeros(n,float)
        cap_rel=max(0.0,float(p2.get('sinr_curvature_cap_rel',0.15)))
        if trust>0 and cap_rel>0:
            t2=max(float(trust)**2,1e-20)
            cc=np.minimum(cc,(cap_rel*self.isac.gamma_c_base)/t2)
            cs=np.minimum(cs,(cap_rel*self.isac.gamma_s_base)/t2)
        cc=np.where(fb_eval.comm_active,np.maximum(cc,0.0),0.0)
        cs=np.where(fb_eval.sense_active,np.maximum(cs,0.0),0.0)
        return cc,cs

    def _observe_sinr_curvature(self,base_eval:FixedBeamEval,JacGc,JacGs,step,alpha,true_eval:FixedBeamEval,trust,source='candidate'):
        """Learn positive fixed-beam SINR linear over-prediction residuals (Appendix A.3(1), Eqs. 978-984)."""
        p2=self.cfg['p2']
        if not bool(p2.get('sinr_curvature_enabled',p2.get('active_isac_curvature_enabled',True))):
            return {'enabled':False,'changed':False}
        try:
            d=np.asarray(step,float).T.reshape(-1)*float(alpha)
            scaled=np.asarray(step,float)/self.scales[None,:]
            eff=float(abs(alpha)*np.max(np.abs(scaled)))
            if not np.isfinite(eff) or eff<=1e-14:
                return {'enabled':True,'changed':False,'effective_scaled_step':eff}
            safety=max(1.0,float(p2.get('sinr_curvature_safety',p2.get('active_isac_curvature_safety',1.25))))
            cap_rel=max(0.0,float(p2.get('sinr_curvature_cap_rel',0.15)))
            floor=max(0.0,float(p2.get('sinr_curvature_error_floor',1e-8)))

            pred_c=base_eval.gamma_c+np.asarray(JacGc,float)@d
            pred_s=base_eval.gamma_s+np.asarray(JacGs,float)@d
            # Eq. (978): optimistic over-prediction residual [pred - true]^+
            err_c=np.where(base_eval.comm_active,pred_c-true_eval.gamma_c,0.0)
            err_s=np.where(base_eval.sense_active,pred_s-true_eval.gamma_s,0.0)
            pos_c=np.where(np.isfinite(err_c) & (err_c>floor),err_c,0.0)
            pos_s=np.where(np.isfinite(err_s) & (err_s>floor),err_s,0.0)

            old_c=np.asarray(getattr(self,'sinr_c_curvature_coeff',np.zeros_like(pred_c)),float)
            old_s=np.asarray(getattr(self,'sinr_s_curvature_coeff',np.zeros_like(pred_s)),float)
            new_c=np.maximum(old_c,safety*pos_c/(eff*eff))
            new_s=np.maximum(old_s,safety*pos_s/(eff*eff))
            if cap_rel>0 and trust>0:
                t2=max(float(trust)**2,1e-20)
                new_c=np.minimum(new_c,(cap_rel*self.isac.gamma_c_base)/t2)
                new_s=np.minimum(new_s,(cap_rel*self.isac.gamma_s_base)/t2)
            changed_c=bool(np.any(new_c>old_c*(1.0+1e-6)+1e-12))
            changed_s=bool(np.any(new_s>old_s*(1.0+1e-6)+1e-12))
            self.sinr_c_curvature_coeff=new_c
            self.sinr_s_curvature_coeff=new_s
            self.sinr_c_curvature_obs=np.asarray(getattr(self,'sinr_c_curvature_obs',np.zeros_like(new_c,int)),int)+(pos_c>0).astype(int)
            self.sinr_s_curvature_obs=np.asarray(getattr(self,'sinr_s_curvature_obs',np.zeros_like(new_s,int)),int)+(pos_s>0).astype(int)
            diag={'enabled':True,'changed':bool(changed_c or changed_s),'source':source,
                  'effective_scaled_step':eff,
                  'max_comm_overpred':float(np.max(pos_c)) if len(pos_c) else 0.0,
                  'max_sense_overpred':float(np.max(pos_s)) if len(pos_s) else 0.0,
                  'learned_comm_slots':int(np.sum(self.sinr_c_curvature_obs>0)),
                  'learned_sense_slots':int(np.sum(self.sinr_s_curvature_obs>0)),
                  'max_c_coeff':float(np.max(new_c)) if len(new_c) else 0.0,
                  'max_s_coeff':float(np.max(new_s)) if len(new_s) else 0.0}
            self._event({'stage':'sinr_curvature_observation',**diag})
            return diag
        except Exception as exc:
            diag={'enabled':True,'changed':False,'source':source,
                  'error':f'{type(exc).__name__}: {str(exc)[:180]}'}
            self._event({'stage':'sinr_curvature_observation_error',**diag})
            return diag

    def _current_state_trust_position_m(self):
        p2=self.cfg['p2']
        if not bool(p2.get('adaptive_state_trust_enabled',True)):
            return float(p2.get('state_tube_position_m',0.0))
        lo=float(p2.get('state_trust_min_m',0.05))
        hi=float(p2.get('state_trust_max_m',2.0))
        value=float(getattr(self,'state_trust_position_m',p2.get('state_trust_initial_m',1.0)))
        return max(lo,min(hi,value))

    def _state_trust_axes_m(self):
        """Optional horizontal enlargement, tied to the original adaptive Z radius.

        Default is exactly the V24 scalar tube. With V25 enabled, the XY radius
        is piecewise linear in Z, with configured initial and maximum anchors.
        """
        z=self._current_state_trust_position_m()
        p=self.cfg['p2']
        if p.get('v27_independent_state_trust',False):
            xy=float(getattr(self,'v27_xy_radius_m',initial_axes(p)[0]))
            return np.array([xy,xy,z],float)
        if not p.get('v25_expand_xy_trust',False):
            return np.full(3,z)
        zi=float(p.get('state_trust_initial_m',1.0))
        zm=float(p.get('state_trust_max_m',2.0))
        xi=float(p.get('v25_xy_trust_initial_m',2.0))
        xm=float(p.get('v25_xy_trust_max_m',5.0))
        if not (0<zi<zm and zi<=xi<=xm and zm<=xm):
            raise ValueError('Invalid V25 XY/Z trust anchors')
        xy=xi*z/zi if z<=zi else xi+(xm-xi)*(z-zi)/(zm-zi)
        return np.array([xy,xy,z],float)

    def set_lexicographic_reference(self, reference_rep, source='P1_INPUT_TRUE_BEMT'):
        """Freeze the outer-loop P1 input geometry for v13 Stage-2 tie-breaking.

        This reference is NOT a hard path constraint and does not change the
        physical P2 feasible set.  It only defines what ``farther from target``
        means in the secondary epsilon-constraint QP so that tiny per-iteration
        degradations cannot accumulate silently across SCP iterations.
        """
        geom=np.asarray(self.geometry(reference_rep),dtype=float)
        if geom.ndim!=2 or geom.shape[1]<3:
            raise ValueError('invalid lexicographic reference geometry')
        self.lexicographic_reference_geometry=geom.copy()
        self.lexicographic_reference_source=str(source)
        targets=np.asarray(self.cfg['scenario']['targets'],dtype=float)
        active=[]
        sensing=getattr(self.plan,'sensing',np.zeros((0,0)))
        for n in range(min(len(geom),len(sensing))):
            sense=np.asarray(sensing[n],dtype=float)
            for k in np.flatnonzero(sense>1e-6):
                if k>=len(targets):
                    continue
                active.append(float(np.linalg.norm(geom[n,:3]-targets[k])))
        self._event({'stage':'lexicographic_reference_initialized',
                     'source':self.lexicographic_reference_source,
                     'scheduler_points':int(len(geom)),
                     'active_sensing_rows':int(len(active)),
                     'min_active_target_distance_m':None if not active else float(min(active)),
                     'max_active_target_distance_m':None if not active else float(max(active))})

    def _sensing_distance_rows_scaled(self,rep,invD):
        """Linearized active-target slant-distance model in scaled QP variables.

        ``rows @ z`` is the first-order *local* distance change from the current
        SCP iterate.  ``reference_offsets`` is the current distance minus the
        immutable v13 P1-input reference distance.  Consequently

            reference_offsets + rows @ z

        is the first-order predicted cumulative distance excess relative to the
        P1 input trajectory. Positive values mean the candidate is farther from
        the sensed target than the P1 reference.
        """
        if getattr(rep,'G',None) is None:
            return np.zeros((0,4*self.M)),[],np.zeros(0)
        geom=self.geometry(rep)
        ref=getattr(self,'lexicographic_reference_geometry',None)
        if ref is None or np.shape(ref)!=np.shape(geom):
            ref=np.asarray(geom,dtype=float)
        targets=np.asarray(self.cfg['scenario']['targets'],dtype=float)
        rows=[];meta=[];offsets=[]
        for n in range(min(len(geom),len(self.plan.sensing))):
            sense=np.asarray(self.plan.sensing[n],dtype=float)
            for k in np.flatnonzero(sense>1e-6):
                if k>=len(targets):
                    continue
                q=np.asarray(geom[n,:3],dtype=float);delta=q-targets[k]
                dist=float(np.linalg.norm(delta))
                refdist=float(np.linalg.norm(np.asarray(ref[n,:3],dtype=float)-targets[k]))
                if not np.isfinite(dist) or dist<=1e-9 or not np.isfinite(refdist):
                    continue
                unit=delta/dist
                raw=unit@np.asarray(rep.G[n,:3,:],dtype=float)
                rows.append(raw*invD)
                offsets.append(dist-refdist)
                meta.append({'slot':int(n),'target':int(k+1),
                             'current_distance_m':dist,'reference_distance_m':refdist,
                             'current_reference_excess_m':dist-refdist})
        if not rows:
            return np.zeros((0,4*self.M)),meta,np.zeros(0)
        return np.vstack(rows),meta,np.asarray(offsets,dtype=float)

    def _position_step_matrix_scaled(self,rep,invD,stride=None):
        """Stack x/y/z linearized state-step rows at scheduler nodes."""
        if getattr(rep,'G',None) is None:
            return np.zeros((0,4*self.M)),[]
        if stride is None:
            stride=max(1,int(self.cfg['p2'].get('lexicographic_state_stride',2)))
        blocks=[];slots=[]
        for n in range(0,len(rep.G),max(1,int(stride))):
            blocks.append(np.asarray(rep.G[n,:3,:],dtype=float)*invD[None,:])
            slots.append(int(n))
        if not blocks:
            return np.zeros((0,4*self.M)),slots
        return np.vstack(blocks),slots

    def _lexicographic_stage1_metrics(self,rep,invD,zvalue):
        away_rows,away_meta,reference_offsets=self._sensing_distance_rows_scaled(rep,invD)
        move_rows,move_slots=self._position_step_matrix_scaled(rep,invD)
        away=np.asarray(away_rows@zvalue,dtype=float) if len(away_rows) else np.zeros(0)
        ref_excess=(reference_offsets+away) if away.size else np.zeros(0)
        move=np.asarray(move_rows@zvalue,dtype=float) if len(move_rows) else np.zeros(0)
        if move.size:
            move3=move.reshape(-1,3)
            max_move=float(np.max(np.linalg.norm(move3,axis=1)))
            rms_move=float(np.sqrt(np.mean(np.sum(move3**2,axis=1))))
        else:
            max_move=rms_move=0.0
        max_away=float(max(0.0,np.max(away))) if away.size else 0.0
        sum_away=float(np.sum(np.maximum(away,0.0))) if away.size else 0.0
        max_ref=float(max(0.0,np.max(ref_excess))) if ref_excess.size else 0.0
        sum_ref=float(np.sum(np.maximum(ref_excess,0.0))) if ref_excess.size else 0.0
        current_max_ref=float(max(0.0,np.max(reference_offsets))) if reference_offsets.size else 0.0
        return {'away_rows':away_rows,'away_meta':away_meta,
                'reference_offsets_m':reference_offsets,
                'move_rows':move_rows,'move_slots':move_slots,
                'max_target_away_m':max_away,'sum_target_away_m':sum_away,
                'max_target_reference_excess_m':max_ref,
                'sum_target_reference_excess_m':sum_ref,
                'current_max_target_reference_excess_m':current_max_ref,
                'max_position_step_m':max_move,'rms_position_step_m':rms_move}

    def _state_trust_diagnostics(self,parent_rep,candidate_rep,parent_controls,candidate_controls):
        """TRUE-vs-linear position-step diagnostics at the configured scheduler grid."""
        out={'available':False,'max_actual_step_m':None,'rms_actual_step_m':None,
             'max_actual_component_step_m':None,
             'max_linear_step_m':None,'max_linear_component_step_m':None,
             'max_linearization_defect_m':None,'max_defect_component_m':None,
             'rms_linearization_defect_m':None,'max_active_target_away_m':None,
             'max_active_target_reference_excess_m':None}
        if parent_rep is None or candidate_rep is None or getattr(parent_rep,'G',None) is None:
            return out
        try:
            g0=self.geometry(parent_rep);g1=self.geometry(candidate_rep)
            actual=np.asarray(g1[:,:3]-g0[:,:3],dtype=float)
            du=np.asarray(candidate_controls-parent_controls,dtype=float).T.reshape(-1)
            linear=np.einsum('nij,j->ni',np.asarray(parent_rep.G[:,:3,:],dtype=float),du)
            defect=actual-linear
            targets=np.asarray(self.cfg['scenario']['targets'],float)
            ref=getattr(self,'lexicographic_reference_geometry',None)
            if ref is None or np.shape(ref)!=np.shape(g0):ref=np.asarray(g0,float)
            away=[];reference_excess=[]
            for n in range(min(len(g0),len(self.plan.sensing))):
                sense=np.asarray(self.plan.sensing[n],float)
                for k in np.flatnonzero(sense>1e-6):
                    if k>=len(targets):continue
                    d0=float(np.linalg.norm(g0[n,:3]-targets[k]))
                    d1=float(np.linalg.norm(g1[n,:3]-targets[k]))
                    dr=float(np.linalg.norm(np.asarray(ref[n,:3])-targets[k]))
                    away.append(d1-d0);reference_excess.append(d1-dr)
            out.update({'available':True,
                'max_actual_step_m':float(np.max(np.linalg.norm(actual,axis=1))),
                'rms_actual_step_m':float(np.sqrt(np.mean(np.sum(actual**2,axis=1)))),
                'rms_xy_step_m':float(np.sqrt(np.mean(np.sum(actual[:,:2]**2,axis=1)))),
                'rms_z_step_m':float(np.sqrt(np.mean(actual[:,2]**2))),
                'max_xy_component_m':float(np.max(np.abs(actual[:,:2]))),
                'max_z_component_m':float(np.max(np.abs(actual[:,2]))),
                'max_xy_defect_component_m':float(np.max(np.abs(defect[:,:2]))),
                'max_z_defect_component_m':float(np.max(np.abs(defect[:,2]))),
                'rms_xy_defect_m':float(np.sqrt(np.mean(np.sum(defect[:,:2]**2,axis=1)))),
                'rms_z_defect_m':float(np.sqrt(np.mean(defect[:,2]**2))),
                'max_xy_linear_component_m':float(np.max(np.abs(linear[:,:2]))),
                'max_z_linear_component_m':float(np.max(np.abs(linear[:,2]))),
                'max_actual_component_step_m':float(np.max(np.abs(actual))),
                'max_linear_step_m':float(np.max(np.linalg.norm(linear,axis=1))),
                'max_linear_component_step_m':float(np.max(np.abs(linear))),
                'max_linearization_defect_m':float(np.max(np.linalg.norm(defect,axis=1))),
                'max_defect_component_m':float(np.max(np.abs(defect))),
                'rms_linearization_defect_m':float(np.sqrt(np.mean(np.sum(defect**2,axis=1)))),
                'max_active_target_away_m':float(max([0.0]+away)),
                'max_active_target_reference_excess_m':float(max([0.0]+reference_excess))})
        except Exception as exc:
            out['error']=f'{type(exc).__name__}: {exc}'
        return out

    def _stage1_constraint_model_diagnostics(self,parent_rep,candidate_rep,parent_controls,candidate_controls):
        """Model-quality diagnostics for the *raw Stage-1 SCP step*.

        V19 deliberately evaluates this before any candidate-local endpoint
        repair.  That separation prevents a successful projection/repair from
        masking a poor parent linearization when the control trust is updated.
        """
        out=self._state_trust_diagnostics(
            parent_rep,candidate_rep,parent_controls,candidate_controls)
        try:
            du=np.asarray(candidate_controls-parent_controls,dtype=float).T.reshape(-1)
            qpred=(np.asarray(parent_rep.boundary[-1,:3],float)
                   +np.asarray(parent_rep.terminal_J[:3],float)@du)
            qtrue=np.asarray(candidate_rep.boundary[-1,:3],float)
            qe=np.asarray(self.cfg['scenario']['qe'],float)
            ep=qtrue-qpred
            endpoint_def=float(np.linalg.norm(ep))
            if out.get('available'):
                out['max_xy_defect_component_m']=max(out['max_xy_defect_component_m'],float(np.max(np.abs(ep[:2]))))
                out['max_z_defect_component_m']=max(out['max_z_defect_component_m'],float(abs(ep[2])))
            out.update({
                'endpoint_predicted_error_m':float(np.linalg.norm(qpred-qe)),
                'endpoint_actual_error_m':float(np.linalg.norm(qtrue-qe)),
                'endpoint_linearization_defect_m':endpoint_def,
            })
            sched=float(out.get('max_linearization_defect_m') or 0.0)
            out['constraint_model_defect_m']=float(max(endpoint_def,sched))
        except Exception as exc:
            out['endpoint_diagnostic_error']=f'{type(exc).__name__}: {exc}'
            if 'constraint_model_defect_m' not in out:
                out['constraint_model_defect_m']=out.get('max_linearization_defect_m')
        return out

    def _composite_repair_model_diagnostics(self,parent_rep,final_rep,
                                            stage1_linear_position_step,
                                            repair_linear_position_step,
                                            stage1_linear_terminal_step=None,
                                            repair_linear_terminal_step=None):
        """TRUE-vs-piecewise-linear diagnostic for Stage-1 + endpoint repair.

        The composite prediction uses the parent Jacobian for the Stage-1 step
        and the candidate-local Jacobian(s) actually used by each accepted
        repair correction.  It is therefore the appropriate V19 diagnostic for
        the repaired composite step; it is intentionally distinct from the raw
        Stage-1 diagnostic used to assess the parent SCP model.
        """
        out={'available':False,'max_actual_step_m':None,
             'max_composite_linear_step_m':None,
             'max_composite_defect_m':None,
             'max_composite_defect_component_m':None,
             'rms_composite_defect_m':None,
             'endpoint_composite_defect_m':None,
             'endpoint_composite_predicted_error_m':None,
             'endpoint_composite_actual_error_m':None}
        try:
            g0=self.geometry(parent_rep);g1=self.geometry(final_rep)
            actual=np.asarray(g1[:,:3]-g0[:,:3],float)
            lin=(np.asarray(stage1_linear_position_step,float)
                 +np.asarray(repair_linear_position_step,float))
            if lin.shape!=actual.shape:
                raise ValueError(f'composite linear shape {lin.shape} != actual {actual.shape}')
            defect=actual-lin
            endpoint_def=None;endpoint_pred_err=None;endpoint_actual_err=None
            ep=np.zeros(3)
            if stage1_linear_terminal_step is not None and repair_linear_terminal_step is not None:
                q0=np.asarray(parent_rep.boundary[-1,:3],float)
                q1=np.asarray(final_rep.boundary[-1,:3],float)
                ep_lin=(np.asarray(stage1_linear_terminal_step,float)
                        +np.asarray(repair_linear_terminal_step,float))
                qpred=q0+ep_lin
                qe=np.asarray(self.cfg['scenario']['qe'],float)
                ep=q1-qpred
                endpoint_def=float(np.linalg.norm(ep))
                endpoint_pred_err=float(np.linalg.norm(qpred-qe))
                endpoint_actual_err=float(np.linalg.norm(q1-qe))
            sched_max=float(np.max(np.linalg.norm(defect,axis=1)))
            combined_max=sched_max if endpoint_def is None else max(sched_max,endpoint_def)
            out.update({
                'available':True,
                'max_actual_step_m':float(np.max(np.linalg.norm(actual,axis=1))),
                'max_actual_component_step_m':float(np.max(np.abs(actual))),
                'max_composite_linear_step_m':float(np.max(np.linalg.norm(lin,axis=1))),
                'max_composite_linear_component_step_m':float(np.max(np.abs(lin))),
                'max_composite_defect_m':float(combined_max),
                'max_composite_xy_defect_component_m':max(float(np.max(np.abs(defect[:,:2]))),float(np.max(np.abs(ep[:2])))),
                'max_composite_z_defect_component_m':max(float(np.max(np.abs(defect[:,2]))),float(abs(ep[2]))),
                'max_composite_defect_component_m':float(np.max(np.abs(defect))),
                'rms_composite_defect_m':float(np.sqrt(np.mean(np.sum(defect**2,axis=1)))),
                'endpoint_composite_defect_m':endpoint_def,
                'endpoint_composite_predicted_error_m':endpoint_pred_err,
                'endpoint_composite_actual_error_m':endpoint_actual_err,
            })
        except Exception as exc:
            out['error']=f'{type(exc).__name__}: {exc}'
        return out

    @staticmethod
    def _endpoint_related_failure_set(failed, allow_speed_only=False):
        failed=set(failed)
        if allow_speed_only:
            return bool(failed) and failed.issubset({'terminal_position','terminal_speed'})
        return bool('terminal_position' in failed and
                    failed.issubset({'terminal_position','terminal_speed'}))

    def _physical_state_trust_rebuild(self,parent_rep,candidate_rep,parent_controls,candidate_controls,control_trust):
        """Check the TRUE accepted step against the algorithmic 3D state trust tube.

        v16 closes two v15 leaks: the main QP tube is only a linearized model,
        and endpoint repair can alter controls after that QP.  A TRUE candidate
        that leaves the current state tube is therefore evidence that the local
        model/repair composition is too aggressive.  We rebuild the QP at a
        smaller *control* trust instead of accepting the out-of-tube step.
        """
        p2=self.cfg['p2']
        if not bool(p2.get('physical_state_trust_gate_enabled',True)):
            return False,None,None
        diag=self._state_trust_diagnostics(parent_rep,candidate_rep,parent_controls,candidate_controls)
        if not diag.get('available',False):
            if p2.get('v27_independent_state_trust',False):
                raise RuntimeError('V27 physical trust gate requires valid state diagnostics')
            return False,None,diag
        tube=float(self._current_state_trust_position_m())
        factor=float(p2.get('physical_state_trust_accept_factor',1.10))
        actual=float(diag.get('max_actual_component_step_m') or 0.0)
        if p2.get('v25_expand_xy_trust',False) or p2.get('v27_independent_state_trust',False):
            axes=self._state_trust_axes_m()
            # Convert component utilization to Z-equivalent metres for the
            # unchanged shrink rule. Do not relax the Z limit.
            actual=tube*max(float(diag['max_xy_component_m'])/max(axes[0],1e-12),
                            float(diag['max_z_component_m'])/max(axes[2],1e-12))
        limit=max(1e-12,factor*tube)
        if actual<=limit:
            return False,None,diag
        safety=float(p2.get('physical_state_trust_rebuild_safety',0.90))
        min_factor=float(p2.get('physical_state_trust_rebuild_min_factor',0.20))
        max_factor=float(p2.get('physical_state_trust_rebuild_max_factor',0.70))
        shrink=safety*np.sqrt(max(tube,1e-12)/max(actual,1e-12))
        shrink=max(min_factor,min(max_factor,shrink))
        suggested=max(float(p2['trust_min']),float(control_trust)*shrink)
        return True,suggested,diag

    def _updated_state_trust_after_accept(self,current,diag,trust_ratio,audit=None,repair_metadata=None,composite_diag=None):
        """Adaptive position-state trust radius for the next SCP iteration.

        This is a numerical globalization rule. It does not alter the physical P2
        feasible set: the tube is always centred on the current iterate and is
        allowed to expand/contract based on TRUE replay model quality and ISAC
        margin.
        """
        p2=self.cfg['p2']
        if not bool(p2.get('adaptive_state_trust_enabled',True)):
            return float(current),'STATE_TRUST_DISABLED'
        lo=float(p2.get('state_trust_min_m',0.05));hi=float(p2.get('state_trust_max_m',2.0))
        cur=max(lo,min(hi,float(current)))
        if not diag or not diag.get('available',False):
            return cur,'STATE_TRUST_NO_DIAGNOSTIC_HOLD'
        defect=float(diag.get('constraint_model_defect_m') or diag.get('max_linearization_defect_m') or 0.0)
        if composite_diag and composite_diag.get('available',False):
            defect=max(defect,float(composite_diag.get('max_composite_defect_m') or 0.0))
        actual=float(diag.get('max_actual_step_m') or 0.0)
        ratio=float(trust_ratio) if trust_ratio is not None and np.isfinite(trust_ratio) else 0.0
        margin=float('inf')
        if audit is not None:
            try:
                mval=audit.get('min_sinr_rel_margin')
                if mval is not None and np.isfinite(float(mval)):
                    margin=float(mval)
            except Exception:
                margin=float('inf')
        shrink_def=float(p2.get('state_trust_defect_shrink_ratio',0.35))*cur
        expand_def=float(p2.get('state_trust_defect_expand_ratio',0.10))*cur
        margin_shrink=float(p2.get('state_trust_isac_margin_shrink',0.05))
        margin_expand=float(p2.get('state_trust_isac_margin_expand',0.12))
        shrink=float(p2.get('state_trust_shrink',0.75));expand=float(p2.get('state_trust_expand',1.15))
        # Difficult endpoint repairs indicate that the local state model is not
        # yet trustworthy enough to justify position-tube expansion.
        difficult=False
        if repair_metadata:
            difficult=(int(repair_metadata.get('repair_iterations',1))>=2 or
                       repair_metadata.get('trigger_mode') in ('EXTENDED_GUARDED','ROBUST_DAMPED','ALTITUDE_LOCK_JOINT','TAIL_FD'))
        if defect>shrink_def or margin<margin_shrink:
            why=[]
            if defect>shrink_def:why.append('NONLINEAR_DEFECT')
            if margin<margin_shrink:why.append('LOW_ISAC_MARGIN')
            return max(lo,cur*shrink),'STATE_TRUST_CONTRACT_'+'_'.join(why)
        utilization=actual/max(cur,1e-12)
        if (not difficult and ratio>=float(p2.get('state_trust_expand_ratio_min',0.85))
                and defect<=expand_def and margin>=margin_expand
                and utilization>=float(p2.get('state_trust_expand_utilization_min',0.55))):
            return min(hi,cur*expand),'STATE_TRUST_EXPAND_GOOD_MODEL'
        if difficult:
            return cur,'STATE_TRUST_REPAIR_HOLD'
        return cur,'STATE_TRUST_HOLD'

    @staticmethod
    def jac_endpoint(rep):
        lam=np.zeros((13,5));lam[12,0]=1;lam[0,1]=1;lam[1,2]=1;lam[2,3]=1
        v=rep.boundary[-1,3:6];nv=np.linalg.norm(v);lam[3:6,4]=v/nv if nv>1e-12 else 0.
        M=len(rep.controls);output=np.zeros((5,4*M))
        for m in range(M-1,-1,-1):
            g=rep.B[m].T@lam
            for j in range(4):output[:,j*M+m]=g[j]
            lam=rep.A[m].T@lam
        return output

    def directional_check(self,U,rep,G,seed=300):
        n=U.shape[0];dt=self.cfg['p2']['fd_dir_step'];tol=self.cfg['p2']['fd_dir_rel_tol']
        # Smooth collective-thrust perturbation avoids BEMT root crossing due to random differential impulses.
        k=np.linspace(0,1,n);reports=[]
        for a in (np.ones(n),np.sin(2*np.pi*k)):
            D=np.zeros_like(U);D[:,0]=a*self.scales[0]
            # Normalize max scaled component to 1.
            step=np.max(abs(D/self.scales));D/=max(step,1e-12)
            ad=float(np.dot(G,np.asarray(D).T.reshape(-1)))
            try:
                plus=self.integ.run(U+dt*D,False);minus=self.integ.run(U-dt*D,False)
                fd=(plus.Eprop-minus.Eprop)/(2*dt);method='central'
            except Exception:
                plus=self.integ.run(U+dt*D,False);fd=(plus.Eprop-rep.Eprop)/dt;method='forward'
            err=abs(fd-ad)/max(abs(fd),abs(ad),1e-5)
            reports.append({'method':method,'adjoint':ad,'physical_fd':fd,'relative_error':err,'passed':err<=tol})
        return {'passed':all(x['passed'] for x in reports),'checks':reports,'tolerance':tol}

    def _control_projection_matrix(self):
        """Return the fine-step projection for optional coarse control groups.

        The physical/control grid remains ``M`` intervals.  When
        ``p2.control_group_count`` is smaller than ``M``, the QP optimizes one
        scaled control increment per group and channel, then replicates that
        increment over the group's fine control intervals.  Thus TRUE-BEMT and
        scheduler geometry are still evaluated on the full fine grid while the
        search direction is restricted to a low-frequency subspace.
        """
        raw=self.cfg['p2'].get('control_group_count',None)
        if raw in (None,0):
            return None,self.M,1
        if isinstance(raw,(list,tuple)):
            groups=[int(g) for g in raw]
            if len(groups)!=4 or any(g<1 or g>self.M or self.M%g for g in groups):
                raise ValueError(f'Expected four group counts dividing M={self.M}: {raw}')
            widths=[self.M//g for g in groups]
            P=np.zeros((4*self.M,sum(groups)),dtype=float)
            offset=0
            for ch,(g,w) in enumerate(zip(groups,widths)):
                P[ch*self.M+np.arange(self.M),offset+np.arange(self.M)//w]=1.0
                offset+=g
            return P,groups,widths
        groups=int(raw)
        if groups<=0 or groups>self.M:
            raise ValueError(f'control_group_count must be in [1,{self.M}], got {groups}')
        if self.M%groups!=0:
            raise ValueError(f'M={self.M} must be divisible by control_group_count={groups}')
        if groups==self.M:
            return None,self.M,1
        width=self.M//groups
        P=np.zeros((4*self.M,4*groups),dtype=float)
        for ch in range(4):
            for m in range(self.M):
                P[ch*self.M+m,ch*groups+(m//width)]=1.0
        return P,groups,width

    def _build_qp(self,rep,G,J,fb_eval:FixedBeamEval,JacGc,JacGs,total_energy,trust):
        """Scaled convex SCP subproblem (Paper 20 Eq. 592 + Appendix A.2-A.3)."""
        if cp is None and _clarabel_mod is None:
            raise RuntimeError('Install cvxpy, clarabel, osqp')
        M=self.M;n=4*M;U=rep.controls
        invD=np.repeat(self.scales,M)
        projection,control_groups,group_width=self._control_projection_matrix()
        decision_n=n if projection is None else projection.shape[1]
        gphysical=self._objective_gradient(G[0])
        gscaled=np.asarray(gphysical,dtype=float)*invD
        obj_scale=max(float(np.max(np.abs(gscaled))),1.0)
        reg=float(self.cfg['p2']['qp_regularization'])
        reg_scaled=max(reg/obj_scale,1e-5)
        reg_mode=self.cfg['p2'].get('v25_regularization','legacy')
        if reg_mode=='full_grid':
            gw_div=1.0
        elif reg_mode=='legacy' and not isinstance(group_width,list):
            gw_div=float(group_width)
        else:
            raise ValueError('Mixed groups require v25_regularization=full_grid')
        qerr=rep.boundary[-1,:3]-np.asarray(self.cfg['scenario']['qe'])
        vnorm=float(np.linalg.norm(rep.boundary[-1,3:6]))
        JJ=np.asarray(J,dtype=float)*invD[None,:]
        row_norm=np.maximum(np.linalg.norm(JJ,axis=1),1.0)
        A_eq=JJ/row_norm[:,None]
        b_eq=-qerr/row_norm
        v0=np.asarray(rep.boundary[-1,3:6],dtype=float)
        vmax=float(self.cfg['flight']['terminal_speed_max'])
        use_soc_speed=(bool(self.cfg['p2'].get('terminal_speed_soc_enabled',False))
                       and getattr(rep,'terminal_J',None) is not None)
        speed_row=None;speed_row_scaled=None;speed_ub_scaled=0.0;Jv_scaled=None;speed_qp_target=vmax
        if use_soc_speed:
            Jv_scaled=np.asarray(rep.terminal_J[3:6],dtype=float)*invD[None,:]
            speed_qp_target=vmax*float(self.cfg['p2'].get('terminal_speed_qp_inner_factor',1.0))
        else:
            speed_row=np.asarray(G[4],dtype=float)*invD
            speed_scale=max(1.0,float(np.linalg.norm(speed_row)))
            speed_row_scaled=speed_row/speed_scale
            speed_ub_scaled=(vmax-vnorm)/speed_scale

        path0=rep.boundary[1:];pathJ=rep.path_J[1:];f=self.cfg['flight']
        hmin_guard=float(f['Hmin'])+float(self.cfg['p2'].get('path_hmin_guard_margin_m',0.0))
        rows=[];ubs=[]
        def add_if_reachable(g,ub):
            row=np.asarray(g,dtype=float)*invD
            reach=trust*float(np.sum(np.abs(row)))
            if ub<=reach+1e-8:
                scale=max(1.0,float(np.linalg.norm(row)))
                rows.append(row/scale);ubs.append(float(ub)/scale)
        for m in range(M):
            z0,ph,th=path0[m,[2,6,7]]
            add_if_reachable(-pathJ[m,0],z0-hmin_guard)
            if getattr(self,'altitude_lock_tolerance_m',None) is not None:
                zref=float(self.altitude_reference_boundary[m+1])
                tol=float(self.altitude_lock_tolerance_m)
                add_if_reachable(pathJ[m,0], zref+tol-z0)
                add_if_reachable(-pathJ[m,0], z0-(zref-tol))
            add_if_reachable(pathJ[m,1],f['phi_max']-ph)
            add_if_reachable(-pathJ[m,1],f['phi_max']+ph)
            add_if_reachable(pathJ[m,2],f['theta_max']-th)
            add_if_reachable(-pathJ[m,2],f['theta_max']+th)
        tube_q=float(self._current_state_trust_position_m())
        tube_a=float(self.cfg['p2'].get('state_tube_attitude_rad',0.0))
        tube_stride=max(1,int(self.cfg['p2'].get('state_tube_slot_stride',4)))
        if tube_q>0 or tube_a>0:
            for ns in range(0,len(rep.G),tube_stride):
                for k in range(6):
                    bound=float(self._state_trust_axes_m()[k]) if k<3 else tube_a
                    if bound<=0:continue
                    r=np.asarray(rep.G[ns,k],dtype=float)
                    add_if_reachable(r,bound)
                    add_if_reachable(-r,bound)
        cc_coeff,cs_coeff=self._sinr_curvature_terms(fb_eval,trust)
        has_sinr_curv=bool(np.any(cc_coeff>0) or np.any(cs_coeff>0))
        curv_rows=[];curv_coeffs=[];curv_ubs=[]
        for ns in range(len(fb_eval.gamma_c)):
            if fb_eval.comm_active[ns]:
                row=-np.asarray(JacGc[ns],dtype=float)*invD
                ub=float(fb_eval.gamma_c[ns]-fb_eval.gamma_c_req[ns])
                c_val=float(cc_coeff[ns])
                reach=trust*float(np.sum(np.abs(row)))
                if c_val>0:
                    scale=max(1.0,float(np.linalg.norm(row)))
                    curv_rows.append(row/scale);curv_coeffs.append(c_val/scale);curv_ubs.append(ub/scale)
                    rows.append(row/scale);ubs.append(ub/scale)
                elif ub<=reach+1e-8:
                    scale=max(1.0,float(np.linalg.norm(row)))
                    rows.append(row/scale);ubs.append(ub/scale)
            if fb_eval.sense_active[ns]:
                row=-np.asarray(JacGs[ns],dtype=float)*invD
                ub=float(fb_eval.gamma_s[ns]-fb_eval.gamma_s_req[ns])
                c_val=float(cs_coeff[ns])
                reach=trust*float(np.sum(np.abs(row)))
                if c_val>0:
                    scale=max(1.0,float(np.linalg.norm(row)))
                    curv_rows.append(row/scale);curv_coeffs.append(c_val/scale);curv_ubs.append(ub/scale)
                    rows.append(row/scale);ubs.append(ub/scale)
                elif ub<=reach+1e-8:
                    scale=max(1.0,float(np.linalg.norm(row)))
                    rows.append(row/scale);ubs.append(ub/scale)
        add_if_reachable(G[0],self.Emax-total_energy)

        # Lazy CVXPY builder: only constructed when direct Clarabel is disabled/fails
        # or if Stage-2 lexicographic tiebreak triggers.
        cvx_cache={'built':False}
        def _ensure_cvx():
            if cvx_cache['built']:
                return cvx_cache['z_decision'],cvx_cache['z'],cvx_cache['cons'],cvx_cache['prob']
            if cp is None:
                raise RuntimeError('Install cvxpy, clarabel, osqp')
            zd=cp.Variable(decision_n)
            zv=(zd if projection is None else projection@zd)
            re_expr=cp.sum_squares(zv)/gw_div
            ob=cp.Minimize((gscaled/obj_scale)@zv+0.5*reg_scaled*re_expr)
            cs=[A_eq@zv==b_eq]
            if use_soc_speed:
                cs.append(cp.norm2(v0+Jv_scaled@zv)<=speed_qp_target)
            else:
                cs.append(speed_row_scaled@zv<=speed_ub_scaled)
            st_inf=cp.Variable(nonneg=True) if has_sinr_curv else None
            if st_inf is not None:
                cs.extend([cp.abs(zv)<=st_inf,st_inf<=trust])
                for cr,cc_v,cu in zip(curv_rows,curv_coeffs,curv_ubs):
                    cs.append(cr@zv+cc_v*cp.square(st_inf)<=cu)
            if rows:
                cs.append(np.vstack(rows)@zv<=np.asarray(ubs))
            newU=cp.vstack([U[:,j]+cp.multiply(invD[j*M:(j+1)*M],zv[j*M:(j+1)*M]) for j in range(4)])
            om2=MIX@newU
            cs.extend([om2>=0,om2<=f['omega_max']**2])
            if st_inf is None:
                cs.append(cp.abs(zv)<=trust)
            pr=cp.Problem(ob,cs)
            cvx_cache.update({'built':True,'z_decision':zd,'z':zv,'cons':cs,'prob':pr})
            return zd,zv,cs,pr

        use_direct=bool(self.cfg['p2'].get('use_direct_clarabel',True)) and (_clarabel_mod is not None)
        reg_diag=reg_scaled*(np.ones(decision_n,dtype=float) if projection is None else np.sum(projection*projection,axis=0))/gw_div
        statuses=[];solver='';solved_decision=None;solved_status='';tqp=time.perf_counter()
        rows_mat=np.vstack(rows) if rows else None
        ubs_vec=np.asarray(ubs) if rows else None
        for name in tuple(self.cfg['p2'].get('qp_solver_order',['CLARABEL','OSQP'])):
            if (use_soc_speed or has_sinr_curv) and name=='OSQP':
                statuses.append('OSQP:SKIPPED_NO_SOC')
                continue
            self._event({'stage':'qp_solver_start','solver':name,'trust':trust,
                         'constraint_rows':len(rows)})
            try:
                if name=='CLARABEL' and use_direct:
                    dec_direct,st_direct=solve_main_qp_clarabel(
                        decision_n=decision_n,M=M,U=U,invD=invD,MIX=MIX,
                        omega_max_sq=float(f['omega_max'])**2,projection=projection,
                        g_obj=gscaled/obj_scale,reg_diag=reg_diag,
                        A_eq=A_eq,b_eq=b_eq,
                        use_soc_speed=use_soc_speed,v0=v0,Jv_scaled=Jv_scaled,
                        speed_qp_target=speed_qp_target,
                        speed_row_scaled=speed_row_scaled,speed_ub_scaled=speed_ub_scaled,
                        lin_rows=rows,lin_ubs=ubs,
                        curv_rows=curv_rows,curv_coeffs=curv_coeffs,curv_ubs=curv_ubs,
                        trust=trust,
                        max_iter=int(self.cfg['p2'].get('clarabel_max_iter',300)),
                        time_limit_s=float(self.cfg['p2'].get('clarabel_time_limit_s',45.)),
                        tol_gap_abs=1e-7,tol_feas=1e-7,
                    )
                    statuses.append(f'CLARABEL_DIRECT:{st_direct}')
                    if dec_direct is None:
                        self._event({'stage':'qp_solver_rejected','solver':name,'status':st_direct})
                        continue
                    decision_value=dec_direct
                    st_label='optimal' if st_direct=='Solved' else 'optimal_inaccurate'
                else:
                    z_decision,z,cons,prob=_ensure_cvx()
                    if name=='OSQP':
                        prob.solve(solver=cp.OSQP,warm_start=True,verbose=False,
                                   eps_abs=1e-5,eps_rel=1e-5,
                                   max_iter=int(self.cfg['p2'].get('osqp_max_iter',15000)),
                                   time_limit=float(self.cfg['p2'].get('osqp_time_limit_s',25.)),
                                   adaptive_rho=True,polishing=True)
                    else:
                        prob.solve(solver=cp.CLARABEL,warm_start=True,verbose=False,
                                   max_iter=int(self.cfg['p2'].get('clarabel_max_iter',300)),
                                   time_limit=float(self.cfg['p2'].get('clarabel_time_limit_s',45.)),
                                   tol_gap_abs=1e-7,tol_feas=1e-7)
                    statuses.append(f'{name}:{prob.status}')
                    if prob.status not in (cp.OPTIMAL,cp.OPTIMAL_INACCURATE) or z_decision.value is None:
                        self._event({'stage':'qp_solver_rejected','solver':name,'status':str(prob.status)})
                        continue
                    decision_value=np.asarray(z_decision.value,dtype=float).reshape(-1)
                    st_label=str(prob.status)
                zz=(decision_value if projection is None else projection@decision_value)
                terminal_lin_res=float(np.linalg.norm(JJ@zz+qerr))
                trust_res=max(0.,float(np.max(abs(zz))-trust))
                candidate_controls=U+(invD*zz).reshape(4,M).T
                rotor2=candidate_controls@MIX.T
                rotor_violation=max(0.,-float(np.min(rotor2)),
                                    float(np.max(rotor2))-f['omega_max']**2)
                if use_soc_speed:
                    speed_lin_res=max(0.,float(np.linalg.norm(v0+Jv_scaled@zz)-speed_qp_target))
                else:
                    speed_lin_res=max(0.,float(speed_row@zz + vnorm - f['terminal_speed_max']))
                path_lin_res=0. if rows_mat is None else max(0.,float(np.max(rows_mat@zz-ubs_vec)))
                quality={'terminal_lin_error_m':terminal_lin_res,
                         'trust_violation':trust_res,
                         'rotor_sq_violation':rotor_violation,
                         'speed_lin_violation_m_s':speed_lin_res,
                         'other_linear_violation':path_lin_res}
                if (not np.all(np.isfinite(zz)) or terminal_lin_res>1e-2 or
                    trust_res>5e-5 or rotor_violation>1e-3 or
                    speed_lin_res>5e-3 or path_lin_res>2e-3):
                    statuses.append(f'{name}:LINEAR_RESIDUAL_REJECTED:{quality}')
                    self._event({'stage':'qp_linear_residual_rejected','solver':name,**quality})
                    continue
                solver=name
                solved_decision=decision_value
                solved_status=st_label
                self._event({'stage':'qp_solver_success','solver':name,'status':st_label,
                             'elapsed_s':round(time.perf_counter()-tqp,3),**quality})
                break
            except Exception as exc:
                statuses.append(f'{name}:{type(exc).__name__}:{exc}')
                self._event({'stage':'qp_solver_error','solver':name,'error':str(exc)[:250]})
        if not solver or solved_decision is None:
            return None,{'status':' | '.join(statuses),'constraints':len(rows),
                         'scaled_variables':n,'decision_variables':decision_n,
                         'control_groups':control_groups,'group_width':group_width,
                         'parameterization':('FULL_FINE' if projection is None else 'GROUPED_COARSE'),
                         'trust_radius':trust,
                         'objective_mode':self.objective_mode,
                         'incumbent_objective_J':self._objective_value(rep),
                         'elapsed_s':round(time.perf_counter()-tqp,3)}
        stage1_decision=solved_decision
        stage1_z=(stage1_decision if projection is None else projection@stage1_decision)
        stage1_pred=-float(gscaled@stage1_z)
        final_z=stage1_z.copy();final_solver=solver;final_status=solved_status
        lex_used=False;lex_status='DISABLED';lex_reason=[];lex_elapsed=0.0
        lex_energy_tol=0.0
        stage1_geom=self._lexicographic_stage1_metrics(rep,invD,stage1_z)
        stage2_geom=None
        p2cfg=self.cfg['p2']
        if bool(p2cfg.get('lexicographic_tiebreak_enabled',True)) and stage1_pred>0:
            trig_ref=float(p2cfg.get('lexicographic_trigger_reference_excess_m',
                                          p2cfg.get('lexicographic_trigger_target_away_m',0.10)))
            trig_move=float(p2cfg.get('lexicographic_trigger_position_step_m',0.75))
            if stage1_geom['max_target_reference_excess_m']>trig_ref:
                lex_reason.append('P1_REFERENCE_EXCESS')
            if stage1_geom['max_position_step_m']>trig_move:
                lex_reason.append('POSITION_STEP')
            self._event({'stage':'lexicographic_check',
                         'triggered':bool(lex_reason),'reason':lex_reason,
                         'reference_mode':'P1_INPUT',
                         'stage1_predicted_drop_J':stage1_pred,
                         'stage1_max_target_away_m':stage1_geom['max_target_away_m'],
                         'stage1_max_target_reference_excess_m':stage1_geom['max_target_reference_excess_m'],
                         'current_max_target_reference_excess_m':stage1_geom['current_max_target_reference_excess_m'],
                         'stage1_max_position_step_m':stage1_geom['max_position_step_m'],
                         'state_trust_position_m':tube_q})
            if lex_reason:
                lex_energy_tol=max(float(p2cfg.get('lexicographic_energy_loss_floor_J',0.005)),
                                   float(p2cfg.get('lexicographic_energy_loss_fraction',0.01))*stage1_pred)
                cap=float(p2cfg.get('lexicographic_energy_loss_cap_J',0.02))
                if cap>0:lex_energy_tol=min(lex_energy_tol,cap)
                # Epsilon-constraint lexicographic stage: preserve essentially
                # all Stage-1 objective decrease, then remove degenerate
                # geometry drift. Positive active-target distance change is
                # penalized; moving closer is free. A small all-position motion
                # term resolves remaining flat directions.
                z_decision,z,cons,_=_ensure_cvx()
                cons2=list(cons)+[gscaled@z <= -stage1_pred+lex_energy_tol]
                away_rows=stage1_geom['away_rows'];move_rows=stage1_geom['move_rows']
                reference_offsets=np.asarray(stage1_geom['reference_offsets_m'],dtype=float)
                terms=[]
                if away_rows.shape[0]:
                    away_scale=max(float(p2cfg.get('lexicographic_target_distance_scale_m',1.0)),1e-6)
                    ref_weight=float(p2cfg.get('lexicographic_reference_excess_weight',
                                                p2cfg.get('lexicographic_target_away_weight',1.0)))
                    # v13: penalize *cumulative* positive slant-distance excess
                    # relative to the immutable P1 input trajectory. Moving
                    # closer than that reference remains free.
                    terms.append(ref_weight*
                                 cp.sum_squares(cp.pos((reference_offsets+away_rows@z)/away_scale))
                                 /away_rows.shape[0])
                if move_rows.shape[0]:
                    move_scale=max(float(tube_q),0.25)
                    terms.append(float(p2cfg.get('lexicographic_position_motion_weight',0.05))*
                                 cp.sum_squares((move_rows@z)/move_scale)/move_rows.shape[0])
                terms.append(float(p2cfg.get('lexicographic_control_regularization',1e-5))*cp.sum_squares(z))
                prob2=cp.Problem(cp.Minimize(sum(terms)),cons2)
                tlex=time.perf_counter();stage2_attempts=[]
                self._event({'stage':'lexicographic_stage2_start','reason':lex_reason,
                             'reference_mode':'P1_INPUT',
                             'energy_loss_tolerance_J':lex_energy_tol,
                             'minimum_predicted_drop_J':stage1_pred-lex_energy_tol,
                             'stage1_max_target_reference_excess_m':stage1_geom['max_target_reference_excess_m']})
                z_decision.value=stage1_decision
                accepted2=None;solver2=''
                for name in tuple(p2cfg.get('qp_solver_order',['CLARABEL','OSQP'])):
                    if (use_soc_speed or has_sinr_curv) and name=='OSQP':
                        stage2_attempts.append('OSQP:SKIPPED_NO_SOC')
                        continue
                    self._event({'stage':'lexicographic_stage2_solver_start','solver':name})
                    try:
                        if name=='OSQP':
                            prob2.solve(solver=cp.OSQP,warm_start=True,verbose=False,
                                        eps_abs=1e-5,eps_rel=1e-5,
                                        max_iter=int(p2cfg.get('osqp_max_iter',15000)),
                                        time_limit=float(p2cfg.get('osqp_time_limit_s',25.)),
                                        adaptive_rho=True,polishing=True)
                        else:
                            prob2.solve(solver=cp.CLARABEL,warm_start=True,verbose=False,
                                        max_iter=int(p2cfg.get('clarabel_max_iter',300)),
                                        time_limit=float(p2cfg.get('clarabel_time_limit_s',45.)),
                                        tol_gap_abs=1e-7,tol_feas=1e-7)
                        stage2_attempts.append(f'{name}:{prob2.status}')
                        if prob2.status not in (cp.OPTIMAL,cp.OPTIMAL_INACCURATE) or z_decision.value is None:
                            continue
                        decision_value2=np.asarray(z_decision.value,dtype=float).reshape(-1)
                        zz=(decision_value2 if projection is None else projection@decision_value2)
                        terminal_lin_res=float(np.linalg.norm(JJ@zz+qerr))
                        trust_res=max(0.,float(np.max(abs(zz))-trust))
                        candidate_controls=U+(invD*zz).reshape(4,M).T
                        rotor2=candidate_controls@MIX.T
                        rotor_violation=max(0.,-float(np.min(rotor2)),
                                            float(np.max(rotor2))-f['omega_max']**2)
                        if use_soc_speed:
                            speed_lin_res=max(0.,float(np.linalg.norm(v0+Jv_scaled@zz)-speed_qp_target))
                        else:
                            speed_lin_res=max(0.,float(speed_row@zz+vnorm-f['terminal_speed_max']))
                        path_lin_res=0. if not rows else max(0.,float(np.max(np.vstack(rows)@zz-np.asarray(ubs))))
                        pred2=-float(gscaled@zz)
                        quality2={'terminal_lin_error_m':terminal_lin_res,
                                  'trust_violation':trust_res,
                                  'rotor_sq_violation':rotor_violation,
                                  'speed_lin_violation_m_s':speed_lin_res,
                                  'other_linear_violation':path_lin_res,
                                  'predicted_drop_J':pred2}
                        if (not np.all(np.isfinite(zz)) or terminal_lin_res>1e-2 or
                            trust_res>5e-5 or rotor_violation>1e-3 or
                            speed_lin_res>5e-3 or path_lin_res>2e-3 or
                            pred2<stage1_pred-lex_energy_tol-1e-5):
                            stage2_attempts.append(f'{name}:LINEAR_RESIDUAL_REJECTED:{quality2}')
                            self._event({'stage':'lexicographic_stage2_rejected','solver':name,**quality2})
                            continue
                        accepted2=zz;solver2=name
                        self._event({'stage':'lexicographic_stage2_solver_success','solver':name,**quality2})
                        break
                    except Exception as exc:
                        stage2_attempts.append(f'{name}:{type(exc).__name__}:{exc}')
                        self._event({'stage':'lexicographic_stage2_solver_error','solver':name,
                                     'error':str(exc)[:250]})
                lex_elapsed=round(time.perf_counter()-tlex,3)
                if accepted2 is not None:
                    final_z=accepted2;final_solver=solver2;final_status=str(prob2.status);lex_used=True;lex_status='USED'
                    stage2_geom=self._lexicographic_stage1_metrics(rep,invD,final_z)
                    self._event({'stage':'lexicographic_stage2_complete','used':True,
                                 'elapsed_s':lex_elapsed,'solver':solver2,
                                 'stage1_predicted_drop_J':stage1_pred,
                                 'stage2_predicted_drop_J':-float(gscaled@final_z),
                                 'stage1_max_target_away_m':stage1_geom['max_target_away_m'],
                                 'stage2_max_target_away_m':stage2_geom['max_target_away_m'],
                                 'stage1_max_target_reference_excess_m':stage1_geom['max_target_reference_excess_m'],
                                 'stage2_max_target_reference_excess_m':stage2_geom['max_target_reference_excess_m'],
                                 'stage1_max_position_step_m':stage1_geom['max_position_step_m'],
                                 'stage2_max_position_step_m':stage2_geom['max_position_step_m']})
                else:
                    lex_status='FALLBACK_STAGE1'
                    self._event({'stage':'lexicographic_stage2_complete','used':False,
                                 'elapsed_s':lex_elapsed,'reason':'NO_VALID_STAGE2_SOLUTION',
                                 'attempts':stage2_attempts})
            else:
                lex_status='NOT_TRIGGERED'
        dvalue=invD*final_z
        step=dvalue.reshape(4,M).T
        pred=-float(gscaled@final_z)
        return step,{'status':final_status,'solver':final_solver,'all_attempts':statuses,
                     'constraints':len(rows),'predicted_drop_J':pred,
                     'scaled_variables':n,'decision_variables':decision_n,
                     'control_groups':control_groups,'group_width':group_width,
                     'parameterization':('FULL_FINE' if projection is None else 'GROUPED_COARSE'),
                     'objective_mode':self.objective_mode,
                     'incumbent_objective_J':self._objective_value(rep),
                     'stage1_predicted_drop_J':stage1_pred,
                     'max_scaled_step':float(np.max(abs(final_z))),
                     'objective_scale':obj_scale,'regularization_scaled':reg_scaled,
                     'state_trust_position_m':tube_q,
                     'sinr_curvature_enabled':has_sinr_curv,
                     'sinr_curvature_comm_slots':int(np.sum(cc_coeff>0)),
                     'sinr_curvature_sense_slots':int(np.sum(cs_coeff>0)),
                     'sinr_linearization_eval':fb_eval,
                     'sinr_linearization_JacGc':np.asarray(JacGc,float),
                     'sinr_linearization_JacGs':np.asarray(JacGs,float),
                     'lexicographic_used':bool(lex_used),'lexicographic_status':lex_status,
                     'lexicographic_trigger_reason':lex_reason,
                     'lexicographic_energy_loss_tolerance_J':lex_energy_tol,
                     'lexicographic_reference_mode':'P1_INPUT',
                     'stage1_max_target_away_m':stage1_geom['max_target_away_m'],
                     'stage1_max_target_reference_excess_m':stage1_geom['max_target_reference_excess_m'],
                     'stage1_current_max_target_reference_excess_m':stage1_geom['current_max_target_reference_excess_m'],
                     'stage1_max_position_step_m':stage1_geom['max_position_step_m'],
                     'stage2_max_target_away_m':None if stage2_geom is None else stage2_geom['max_target_away_m'],
                     'stage2_max_target_reference_excess_m':None if stage2_geom is None else stage2_geom['max_target_reference_excess_m'],
                     'stage2_max_position_step_m':None if stage2_geom is None else stage2_geom['max_position_step_m'],
                     'lexicographic_elapsed_s':lex_elapsed,
                     'elapsed_s':round(time.perf_counter()-tqp,3)}

    def _fixed_beam_sinr_guard_rows(self, local, guard_rel: float = 0.25):
        """Build linearized fixed-beam SINR guard rows for restoration/repair QPs."""
        if getattr(local, 'G', None) is None:
            return [], []
        geom_local = self.geometry(local)
        fb_local = self.isac.evaluate(geom_local, need_grad=True)
        ir_rows = []
        ir_rhs = []
        for ns in range(len(fb_local.gamma_c)):
            if fb_local.comm_active[ns]:
                req = float(fb_local.gamma_c_req[ns])
                margin = float(fb_local.gamma_c[ns]) - req
                if margin < guard_rel * max(req, 1e-12):
                    ir_rows.append(-fb_local.grad_z_c[ns] @ np.asarray(local.G[ns], float))
                    ir_rhs.append(0.80 * max(margin, 0.0) if margin > 0.0 else margin)
            if fb_local.sense_active[ns]:
                req = float(fb_local.gamma_s_req[ns])
                margin = float(fb_local.gamma_s[ns]) - req
                if margin < guard_rel * max(req, 1e-12):
                    ir_rows.append(-fb_local.grad_z_s[ns] @ np.asarray(local.G[ns], float))
                    ir_rhs.append(0.80 * max(margin, 0.0) if margin > 0.0 else margin)
        return ir_rows, ir_rhs

    def _restore_terminal(self,U,initial_rep=None,max_updates=None):
        """Joint position/speed feasibility restoration before energy descent.

        The legacy initializer projected terminal *position* only.  In the K=5
        case this reduced the endpoint error but drove terminal speed onto its
        hard limit, after which no further position-only correction was
        acceptable.  This restoration re-linearizes at every TRUE-BEMT replay
        and solves the same constrained endpoint-repair QP used by the main SCP,
        so terminal position and terminal velocity are repaired together.

        Acceptance is still decided exclusively by fresh TRUE-BEMT replay plus
        the complete ISAC/energy audit; the QP is only a local proposal model.
        """
        from .endpoint_repair import solve_true_endpoint_repair_qp

        report=[]; p2=self.cfg['p2']; f=self.cfg['flight']
        tol=float(p2['endpoint_tol_m'])
        speed_max=float(f['terminal_speed_max'])
        if max_updates is None:
            max_updates=int(p2.get('initial_restoration_max_iterations',8))
        current=np.asarray(U,dtype=float).copy()
        rep=self.integ.run(current,False) if initial_rep is None else initial_rep
        baseline_error=float(rep.stats['terminal_pos_error'])
        baseline_speed=float(rep.stats['terminal_speed'])
        if baseline_error<=tol and baseline_speed<=speed_max+1e-8:
            return current,{'status':'ALREADY_WITHIN_TOLERANCE','mode':'JOINT_POSITION_SPEED_QP',
                            'before_m':baseline_error,'after_m':baseline_error,
                            'before_speed_m_s':baseline_speed,'after_speed_m_s':baseline_speed,
                            'updates':report}

        cap=float(p2.get('initial_restoration_max_scaled_step',
                         p2.get('restoration_max_scaled_step',0.02)))
        min_progress=float(p2.get('initial_restoration_min_progress_m',1e-4))
        line_search=tuple(p2.get('initial_restoration_line_search',
                                 [1.0,0.5,0.25,0.125,0.0625]))

        for iteration in range(max_updates):
            # Sensitivities are always regenerated at the current physical
            # trajectory; stale initial Jacobians are deliberately forbidden.
            local=self.integ.run(current,True,guard_paths=True)
            pos0=float(local.stats['terminal_pos_error'])
            speed0=float(local.stats['terminal_speed'])
            if pos0<=tol and speed0<=speed_max+1e-8:
                rep=local
                break

            fresh_adjoint=self.jac_endpoint(local)[:4]
            rest_kwargs={'adjoint_rows':fresh_adjoint,'enforce_propulsion_improvement':False}
            ir_rows,ir_rhs=self._fixed_beam_sinr_guard_rows(
                local,float(p2.get('repair_sinr_guard_rel_margin',0.25)))
            if ir_rows:
                rest_kwargs['isac_rows']=ir_rows
                rest_kwargs['isac_rhs']=ir_rhs
            dU,info=solve_true_endpoint_repair_qp(
                local,self.cfg,self.scales,local.Eprop,cap,self._event,
                **rest_kwargs)
            entry={'iteration':iteration+1,'before_m':pos0,
                   'before_speed_m_s':speed0,'qp':info}
            if dU is None:
                entry['status']='JOINT_REPAIR_QP_FAILED'
                report.append(entry)
                rep=local
                break

            accepted=False
            best=None
            # Prefer lower endpoint error while preserving an explicit speed
            # margin.  The QP itself targets 0.9*v_max; TRUE replay remains the
            # authority because the terminal model is only first order.
            for gamma in line_search:
                gamma=float(gamma)
                if not 0<gamma<=1: continue
                candU=current+gamma*np.asarray(dU,float)
                try:
                    cand=self.integ.run(candU,False,guard_paths=True)
                    ds=cand.stats
                    speed_cap=max(speed_max,speed0)
                    flight_ok=(ds['alt_min']>=f['Hmin']-1e-8 and
                               ds['roll_abs_max']<=f['phi_max']+1e-8 and
                               ds['pitch_abs_max']<=f['theta_max']+1e-8 and
                               ds['rotor_min']>=-1e-8 and
                               ds['rotor_max']<=f['omega_max']+1e-8 and
                               ds['terminal_speed']<=speed_cap+1e-8 and
                               self._altitude_lock_metrics(cand)['ok'])
                    new_err=float(ds['terminal_pos_error'])
                    new_speed=float(ds['terminal_speed'])
                    speed_improved=(speed0>speed_max+1e-8 and new_speed<speed0-1e-4)
                    if not flight_ok or (new_err>pos0-min_progress and not speed_improved):
                        continue
                    fb=self.isac.evaluate(self.geometry(cand),need_grad=False)
                    audit=self.audit(cand,fb)
                    if not all(v for k,v in audit['checks'].items()
                               if k not in ('terminal_position','terminal_speed')):
                        continue
                    # Among admissible line-search candidates, first minimize
                    # endpoint error and then terminal speed.
                    score=(new_err,new_speed)
                    if best is None or score<best[0]:
                        best=(score,gamma,candU,cand,audit)
                except Exception as exc:
                    entry.setdefault('trial_errors',[]).append(
                        {'gamma':gamma,'error':f'{type(exc).__name__}: {str(exc)[:220]}'})

            if best is None:
                entry['status']='NO_TRUE_REPLAY_IMPROVEMENT'
                report.append(entry)
                rep=local
                break

            _,gamma,current,cand,audit=best
            rep=cand
            entry.update({'status':'ACCEPTED','gamma':float(gamma),
                          'after_m':float(cand.stats['terminal_pos_error']),
                          'after_speed_m_s':float(cand.stats['terminal_speed']),
                          'max_scaled_step':float(np.max(np.abs(
                              gamma*np.asarray(dU,float)/self.scales[None,:]))),
                          'Eprop_J':float(cand.Eprop),
                          'E_total_J':float(audit['E_total_J'])})
            report.append(entry)
            print(f'[P2] joint endpoint restoration {iteration+1}: '
                  f'{pos0:.5f}m/{speed0:.5f}m/s -> '
                  f'{entry["after_m"]:.5f}m/{entry["after_speed_m_s"]:.5f}m/s',
                  flush=True)
            if (rep.stats['terminal_pos_error']<=tol and
                    rep.stats['terminal_speed']<=speed_max+1e-8):
                break

        final_error=float(rep.stats['terminal_pos_error'])
        final_speed=float(rep.stats['terminal_speed'])
        return current,{'status':'RESTORED_FEASIBLE'
                           if final_error<=tol and final_speed<=speed_max+1e-8
                           else 'RESTORATION_INCOMPLETE',
                        'mode':'JOINT_POSITION_SPEED_QP',
                        'before_m':baseline_error,'after_m':final_error,
                        'before_speed_m_s':baseline_speed,
                        'after_speed_m_s':final_speed,
                        'updates':report}

    def _updated_trust_after_accept(self, trust, ratio, alpha,
                                    actual_scaled_step_inf, repair_metadata=None,
                                    raw_state_diagnostics=None, composite_state_diagnostics=None,
                                    state_trust_position_m=None):
        """Physically informed SCP trust update, including true repair effort.

        IMPORTANT: a near-one energy agreement ratio AFTER a terminal repair
        does not certify a good, unrepaired terminal model at full alpha.
        A candidate requiring extended/multi-pass repair should NOT trigger
        unconditional 1.4x enlargement of the next trust region.

        The defect cap below is a conservative engineering heuristic; physical
        TRUE-BEMT+SOCP replay remains the sole acceptance authority. It may
        sacrifice short-term energy improvement, which must be checked by A/B.
        """
        p2=self.cfg['p2']
        trust=float(trust)
        ratio=float(ratio)
        alpha=float(alpha)
        actual=float(actual_scaled_step_inf)
        floor=float(p2['trust_min'])
        upper=float(p2['trust_max'])
        if not (np.isfinite(trust) and trust>0):
            return floor, 'INVALID_TRUST_RESET'
        if not np.isfinite(actual) or actual<=0:
            return max(floor,trust*float(p2['shrink'])), 'INVALID_STEP_CONTRACT'
        shrink_alpha=float(p2.get('trust_alpha_contraction_threshold',0.5))
        growth=float(p2.get('trust_accepted_step_multiplier',1.5))
        if alpha<shrink_alpha:
            target=growth*actual
            next_trust=max(floor,min(trust,target))
            return next_trust, 'PHYSICAL_ACCEPTED_STEP_CONTRACT'
        if not np.isfinite(ratio):
            return max(floor,trust*float(p2['shrink'])), 'INVALID_RATIO_CONTRACT'
        if ratio>0.75:
            next_trust=min(upper,trust*float(p2['expand']))
            reason='MODEL_AGREEMENT_EXPAND'
        elif ratio<0.25:
            next_trust=max(floor,trust*float(p2['shrink']))
            reason='LOW_AGREEMENT_CONTRACT'
        else:
            next_trust=trust
            reason='KEEP_TRUST'

        # V19: objective agreement alone is insufficient.  The control trust
        # may expand only when the *raw, unrepaired* Stage-1 state/terminal
        # linearization is also locally accurate.  A candidate-local repair is
        # a projection onto feasibility, not evidence that the parent model was
        # good.  Repaired composite-model quality is checked separately.
        if (bool(p2.get('control_trust_constraint_model_gate_enabled',True))
                and raw_state_diagnostics is not None):
            tube=float(state_trust_position_m if state_trust_position_m is not None
                       else self._current_state_trust_position_m())
            tube=max(tube,1e-12)
            raw_def=None
            if raw_state_diagnostics and raw_state_diagnostics.get('available',False):
                try: raw_def=float(raw_state_diagnostics.get('constraint_model_defect_m'))
                except (TypeError,ValueError): raw_def=None
            comp_def=None
            if composite_state_diagnostics and composite_state_diagnostics.get('available',False):
                try: comp_def=float(composite_state_diagnostics.get('max_composite_defect_m'))
                except (TypeError,ValueError): comp_def=None
            if p2.get('v27_independent_state_trust',False):
                axes=self._state_trust_axes_m()[[0,2]]
                raw_norm=normalized_defects(raw_state_diagnostics,axes)
                comp_norm=normalized_defects(composite_state_diagnostics,axes,True)
                raw_def=None if raw_norm is None else max(raw_norm)*tube
                comp_def=None if comp_norm is None else max(comp_norm)*tube
                if repair_metadata is not None and comp_norm is None and next_trust>trust:
                    next_trust=trust;reason='COMPOSITE_MODEL_UNKNOWN_NO_EXPAND'
            expand_ratio=float(p2.get('control_trust_constraint_expand_defect_ratio',0.25))
            contract_ratio=float(p2.get('control_trust_constraint_contract_defect_ratio',1.0))
            comp_expand_ratio=float(p2.get('control_trust_composite_expand_defect_ratio',0.25))
            defects=[x for x in (raw_def,comp_def) if x is not None and np.isfinite(x)]
            if raw_def is None or not np.isfinite(raw_def):
                # Missing raw model diagnostics cannot justify enlargement.
                if next_trust>trust:
                    next_trust=trust
                    reason='CONSTRAINT_MODEL_UNKNOWN_NO_EXPAND'
            elif raw_def>contract_ratio*tube:
                next_trust=max(floor,min(next_trust,trust*float(p2['shrink'])))
                reason='CONSTRAINT_MODEL_DEFECT_CONTRACT'
            elif next_trust>trust and raw_def>expand_ratio*tube:
                next_trust=trust
                reason='CONSTRAINT_MODEL_DEFECT_NO_EXPAND'
            if comp_def is not None and np.isfinite(comp_def):
                if comp_def>contract_ratio*tube:
                    next_trust=max(floor,min(next_trust,trust*float(p2['shrink'])))
                    reason='COMPOSITE_REPAIR_MODEL_DEFECT_CONTRACT'
                elif next_trust>trust and comp_def>comp_expand_ratio*tube:
                    next_trust=trust
                    reason='COMPOSITE_REPAIR_MODEL_DEFECT_NO_EXPAND'

        if repair_metadata is None:
            return next_trust,reason
        # The first replay at alpha=1 is the real nonlinear defect. It is
        # NOT inferred from a QP linearized residual or a predicted J drop.
        mode=str(repair_metadata.get('trigger_mode','')).upper()
        iterations=repair_metadata.get('repair_iterations',1)
        defect=repair_metadata.get('initial_terminal_error_m',float('nan'))
        gamma=repair_metadata.get('repair_gamma',1.0)
        try:
            iterations=int(iterations)
            defect=float(defect)
            gamma=float(gamma)
        except (ValueError,TypeError):
            return max(floor,min(trust,next_trust)), 'REPAIR_UNKNOWN_EFFORT_HOLD'
        if (not np.isfinite(defect) or defect<0 or
                not np.isfinite(gamma) or not 0<gamma<=1 or
                iterations<1 or mode not in ('STANDARD','EXTENDED_GUARDED','ROBUST_DAMPED','ALTITUDE_LOCK_JOINT','TAIL_FD','TERMINAL_SPEED')):
            return max(floor,min(trust,next_trust)), 'REPAIR_UNKNOWN_EFFORT_HOLD'
        # Only restrict expansion; never override an already justified shrink.
        cap=next_trust
        reasons=[]
        repair_expand_block=float(p2.get('trust_repair_expand_block_defect_m',0.25))
        if np.isfinite(defect) and defect>=repair_expand_block:
            # A candidate-local repair of a material terminal defect means the
            # unrepaired local model is not accurate enough to justify trust
            # expansion, even when the post-repair energy ratio is excellent.
            cap=min(cap,float(trust))
            reasons.append('REPAIR_DEFECT_NO_EXPAND')
        if iterations>=int(p2.get('trust_repair_multi_iteration_threshold',2)):
            mult=float(p2.get('trust_repair_multi_iteration_factor',1.0))
            cap=min(cap,trust*mult)
            reasons.append('MULTI_ITER')
        if mode=='EXTENDED_GUARDED':
            mult=float(p2.get('trust_repair_extended_factor',0.75))
            cap=min(cap,trust*mult)
            reasons.append('EXTENDED')
        elif mode=='ROBUST_DAMPED':
            mult=float(p2.get('trust_repair_robust_factor',0.75))
            cap=min(cap,trust*mult)
            reasons.append('ROBUST_DAMPED')
        elif mode=='ALTITUDE_LOCK_JOINT':
            mult=float(p2.get('trust_repair_altitude_joint_factor',1.0))
            cap=min(cap,trust*mult)
            reasons.append('ALTITUDE_JOINT')
        elif mode=='TAIL_FD':
            mult=float(p2.get('trust_repair_tail_fd_factor',0.8))
            cap=min(cap,trust*mult)
            reasons.append('TAIL_FD')
        if gamma<1.0:
            mult=float(p2.get('trust_repair_line_search_factor',0.9))
            cap=min(cap,trust*mult)
            reasons.append('REPAIR_LINE_SEARCH')
        soft=float(p2.get('trust_repair_soft_defect_m',2.0))
        safety=float(p2.get('trust_repair_defect_safety',0.9))
        least=float(p2.get('trust_repair_min_defect_factor',0.6))
        if defect>soft>0:
            # sqrt is motivated by O(||delta-u||^2) terminal curvature,
            # but this is only a damping heuristic, not a certified bound.
            factor=max(least,min(1.0,safety*np.sqrt(soft/defect)))
            cap=min(cap,trust*factor)
            reasons.append('LARGE_TERMINAL_DEFECT')
        if cap<next_trust-1e-15:
            return max(floor,min(upper,cap)), 'REPAIR_EFFORT_GUARD_'+'_'.join(reasons)
        return next_trust,reason

    def _suggest_trust_from_nonlinear_defect(self, trust, defect_m):
        """Suggest a smaller control trust radius after a gross TRUE-model defect.

        v15 uses this only when the full-alpha QP direction leaves the local
        endpoint model by more than the bounded robust-repair region.  Instead
        of accepting an alpha~1e-2 scaled version of the *same* direction, the
        outer SCP rebuilds the QP at a smaller trust radius.  The square-root
        scaling is consistent with a second-order endpoint defect heuristic.
        """
        p2=self.cfg['p2']
        trust=float(trust);defect=float(defect_m)
        floor=float(p2['trust_min'])
        if not (np.isfinite(trust) and trust>0 and np.isfinite(defect) and defect>0):
            return max(floor,trust*float(p2.get('shrink',0.5)))
        target=float(p2.get('model_defect_rebuild_target_m',3.0))
        safety=float(p2.get('model_defect_rebuild_safety',0.9))
        min_factor=float(p2.get('model_defect_rebuild_min_factor',0.10))
        max_factor=float(p2.get('model_defect_rebuild_max_factor',0.50))
        factor=safety*np.sqrt(max(target,1e-9)/max(defect,1e-9))
        factor=max(min_factor,min(max_factor,factor))
        return max(floor,trust*factor)

    def _convergence_observation(self, physical_drop_J, predicted_drop_J, alpha, repair_metadata=None):
        """Return whether one accepted step is small enough to count toward convergence.

        A tiny accepted line-search step is *not* evidence of convergence when
        the full local model still predicts a large decrease.  v15 therefore
        requires both the physical improvement and the alpha-scaled predicted
        improvement to be small, with a non-micro line-search factor.
        """
        p2=self.cfg['p2']
        try:
            phys=float(physical_drop_J);pred=float(predicted_drop_J);a=float(alpha)
        except (TypeError,ValueError):
            return False,{}
        eff_pred=a*pred
        phys_tol=float(p2.get('convergence_objective_drop_J',p2.get('convergence_prop_drop_J',0.05)))
        pred_tol=float(p2.get('convergence_predicted_drop_J',0.10))
        min_alpha=float(p2.get('convergence_min_alpha',0.5))
        difficult=False
        if repair_metadata:
            mode=str(repair_metadata.get('trigger_mode','')).upper()
            nit=int(repair_metadata.get('repair_iterations',1) or 1)
            difficult=(mode in ('ROBUST_DAMPED','TAIL_FD') or nit>1)
        ok=bool(np.isfinite(phys) and np.isfinite(eff_pred) and phys>=0
                and phys<=phys_tol and eff_pred<=pred_tol and a>=min_alpha
                and not difficult)
        return ok,{'physical_drop_J':phys,'effective_predicted_drop_J':eff_pred,
                   'physical_threshold_J':phys_tol,'predicted_threshold_J':pred_tol,
                   'alpha':a,'min_alpha':min_alpha,'difficult_repair':difficult}

    def _endpoint_adaptive_alpha(self,alpha,endpoint_error_m):
        """Conservative physical line search based on measured endpoint error.

        The small-step quadratic approximation gives e(alpha) ≈ C*alpha²
        if the endpoint linearization is correct. We cap the reduction to 0.5,
        because the regime may be strongly nonlinear. The terminal error still
        has to pass TRUE-BEMT and independent SOCP recourse to be accepted.
        """
        p2=self.cfg['p2']
        target=0.5*float(p2['endpoint_tol_m'])
        if not np.isfinite(endpoint_error_m) or endpoint_error_m<=target:return None
        safety=float(p2.get('endpoint_backtrack_safety',0.65))
        scale=min(0.5,safety*np.sqrt(target/max(endpoint_error_m,1e-30)))
        candidate=float(alpha)*max(scale,1e-5)
        floor=float(p2.get('minimum_line_search_alpha',5e-6))
        if candidate<floor:return None
        return candidate

    def _try_true_endpoint_repair(self,candU,cand,incumbent,iteration,trial,alpha,trust,qp,
                                  *,allow_altitude_lock_failure=False,
                                  trigger_override_m=None,repair_mode_override=None):
        """Candidate-local TRUE repair for endpoint and optional altitude-tube defects.

        v11 keeps the original endpoint-only repair unchanged for the paper P2,
        but diagnostic Altitude-Locked runs may repair a candidate that violates
        terminal position and the diagnostic altitude tube simultaneously.  The
        correction is still accepted only after a fresh 0.05-s TRUE-BEMT replay,
        full flight checks, all configured scheduler-slot SOCP recourse calls, and energy-budget audit.
        """
        from .endpoint_repair import (endpoint_repair_eligible,
                                      endpoint_repair_trigger_mode,
                                      solve_true_endpoint_repair_qp)
        p2=self.cfg['p2']; f=self.cfg['flight']
        lock0=self._altitude_lock_metrics(cand)
        endpoint_error=float(cand.stats['terminal_pos_error'])
        # V19 projected-SCP accounting: preserve the raw Stage-1 model quality
        # before any candidate-local endpoint projection/repair.
        parent_controls=np.asarray(getattr(incumbent,'controls',getattr(cand,'controls',candU)),float)
        raw_stage1_diag=self._stage1_constraint_model_diagnostics(
            incumbent,cand,parent_controls,np.asarray(candU,float))
        try:
            du_stage1=np.asarray(candU,float)-parent_controls
            du_stage1_flat=du_stage1.T.reshape(-1)
            stage1_linear_position_step=np.einsum(
                'nij,j->ni',np.asarray(incumbent.G[:,:3,:],float),du_stage1_flat)
            stage1_linear_terminal_step=(np.asarray(incumbent.terminal_J[:3],float)
                                         @du_stage1_flat)
        except Exception:
            stage1_linear_position_step=np.zeros((len(self.geometry(incumbent)),3),float)
            stage1_linear_terminal_step=np.zeros(3,float)
        repair_linear_position_step=np.zeros_like(stage1_linear_position_step)
        repair_linear_terminal_step=np.zeros(3,float)
        if repair_mode_override is not None:
            mode=str(repair_mode_override)
            limit=float(trigger_override_m if trigger_override_m is not None
                        else p2.get('repair_extended_trigger_error_m',3.5))
            s=cand.stats
            eligible=bool(
                p2.get('true_endpoint_repair_enabled',True)
                and np.isfinite(endpoint_error) and endpoint_error<=limit
                and ((self.objective_mode!='PROPULSION') or incumbent.Eprop-cand.Eprop>=p2['epsilon_prop_J'])
                and np.isfinite(cand.Eprop)
                and np.isfinite(s['terminal_speed'])
                and s['terminal_speed']<=f['terminal_speed_max']+1e-8
                and s['alt_min']>=f['Hmin']-1e-8
                and s['roll_abs_max']<=f['phi_max']+1e-8
                and s['pitch_abs_max']<=f['theta_max']+1e-8
                and s['rotor_min']>=-1e-8
                and s['rotor_max']<=f['omega_max']+1e-8)
            if not eligible:return None
        elif allow_altitude_lock_failure:
            if not (p2.get('repair_altitude_joint_enabled',True)
                    and lock0['enabled'] and not lock0['ok']):
                return None
            s=cand.stats
            max_terminal=float(p2.get('repair_altitude_joint_max_terminal_m',
                                      p2.get('repair_extended_trigger_error_m',3.5)))
            overshoot=max(0.0,float(lock0['max_abs_fine_deviation_m'])-float(lock0['tolerance_m']))
            max_overshoot=float(p2.get('repair_altitude_joint_max_overshoot_m',2.5))
            eligible=bool(
                p2.get('true_endpoint_repair_enabled',True)
                and np.isfinite(endpoint_error) and endpoint_error<=max_terminal
                and np.isfinite(overshoot) and overshoot<=max_overshoot
                and ((self.objective_mode!='PROPULSION') or incumbent.Eprop-cand.Eprop>=p2['epsilon_prop_J'])
                and np.isfinite(cand.Eprop)
                and np.isfinite(s['terminal_speed'])
                and s['terminal_speed']<=f['terminal_speed_max']+1e-8
                and s['alt_min']>=f['Hmin']-1e-8
                and s['roll_abs_max']<=f['phi_max']+1e-8
                and s['pitch_abs_max']<=f['theta_max']+1e-8
                and s['rotor_min']>=-1e-8
                and s['rotor_max']<=f['omega_max']+1e-8)
            if not eligible:
                self._event({'stage':'altitude_endpoint_repair_skipped','iter':iteration,
                             'trial':trial,'alpha':alpha,'terminal_error_m':endpoint_error,
                             'altitude_lock_overshoot_m':overshoot,
                             'max_terminal_trigger_m':max_terminal,
                             'max_altitude_overshoot_m':max_overshoot})
                return None
            mode='ALTITUDE_LOCK_JOINT'
        else:
            if not endpoint_repair_eligible(
                    cand,incumbent.Eprop,self.cfg,
                    require_prop_improvement=(self.objective_mode=='PROPULSION')):
                return None
            mode=endpoint_repair_trigger_mode(cand,self.cfg)
        inner_target=float(p2.get('repair_accept_position_m',0.025))
        if not 0<float(p2.get('repair_target_position_m',0.015))<=inner_target<float(p2['endpoint_tol_m']):
            self._event({'stage':'endpoint_repair_skipped','iter':iteration,'trial':trial,
                         'reason':'INVALID_REPAIR_INNER_TARGET'})
            return None
        start=time.perf_counter()
        Ucur=np.asarray(candU,float).copy()
        physical=cand
        cap=max(float(p2.get('repair_trust_min',1e-7)),
                float(p2.get('repair_trust_fraction',0.25))*float(trust))
        cap=min(float(p2.get('repair_trust_max',0.005)),cap)
        if mode=='EXTENDED_GUARDED':
            cap=max(float(p2.get('repair_trust_min',1e-7)),
                    cap*float(p2.get('repair_extended_trust_factor',0.75)))
        elif mode=='ROBUST_DAMPED':
            # Moderate nonlinear endpoint defects are repaired by repeated
            # candidate-local re-linearization rather than by a brittle hard
            # cutoff. Keep a bounded but useful repair radius and rely on the
            # TRUE replay line search for damping.
            cap=max(float(p2.get('repair_trust_min',1e-7)),
                    cap*float(p2.get('repair_robust_trust_factor',1.0)))
            cap=min(float(p2.get('repair_trust_max',0.005)),cap)
        elif mode=='ALTITUDE_LOCK_JOINT':
            cap=min(float(p2.get('repair_trust_max',0.005)),
                    max(cap,float(p2.get('repair_altitude_joint_trust_fraction',0.75))*float(trust)))
        self._event({'stage':'endpoint_repair_start','iter':iteration,'trial':trial,
                     'alpha':alpha,'trigger_mode':mode,'repair_trust_cap':cap,
                     'inner_accept_target_m':inner_target,
                     'initial_terminal_m':cand.stats['terminal_pos_error'],
                     'initial_altitude_lock':lock0,
                     'initial_Eprop_J':cand.Eprop,'parent_Eprop_J':incumbent.Eprop})
        reasons=[]
        max_iter=int(p2.get('repair_max_iterations',4))

        allow_speed_repair=bool(p2.get('repair_terminal_speed_enabled',False))
        def repair_merit(rep):
            # Preserve the legacy endpoint-only ranking unless altitude lock or
            # terminal-speed repair is active.
            if mode=='ALTITUDE_LOCK_JOINT':
                term=max(0.0,float(rep.stats['terminal_pos_error'])-inner_target)
                lock=self._altitude_lock_metrics(rep)
                alt=0.0
                if lock['enabled']:
                    alt=max(0.0,float(lock['max_abs_fine_deviation_m'])-float(lock['tolerance_m']))
                    alt/=max(float(lock['tolerance_m']),0.1)
                return term/max(inner_target,1e-6)+alt
            if allow_speed_repair and (mode=='TERMINAL_SPEED' or float(cand.stats['terminal_speed'])>float(f['terminal_speed_max'])+1e-8):
                term=max(0.0,float(rep.stats['terminal_pos_error'])-inner_target)/max(inner_target,1e-6)
                spd=max(0.0,float(rep.stats['terminal_speed'])-float(f['terminal_speed_max']))/max(float(f['terminal_speed_max']),1e-3)
                return term+spd
            return float(rep.stats['terminal_pos_error'])

        for i in range(max_iter):
            try:
                tder=time.perf_counter()
                local=self.integ.run(Ucur,True,guard_paths=True)
                drift=float(np.linalg.norm(local.boundary[-1,:3]-physical.boundary[-1,:3]))
                if drift>float(p2.get('repair_determinism_tol_m',1e-3)):
                    reasons.append(f'non-deterministic replay drift={drift:.6g}m')
                    break
                fresh_adjoint=None
                if getattr(local,'A',None) is not None and getattr(local,'B',None) is not None:
                    fresh_adjoint=self.jac_endpoint(local)[:4]
                    reference=np.vstack([local.terminal_J[12],local.terminal_J[:3]])
                    rel=float(np.linalg.norm(fresh_adjoint-reference)
                              /max(1.,np.linalg.norm(fresh_adjoint),np.linalg.norm(reference)))
                    self._event({'stage':'endpoint_repair_adjoint_consistency',
                                 'iter':iteration,'trial':trial,'alpha':alpha,
                                 'repair_iter':i+1,'relative_error':rel,
                                 'passed':bool(np.isfinite(rel) and rel<1e-8)})
                    if not np.isfinite(rel) or rel>=1e-8:
                        reasons.append('CANDIDATE_ADJOINT_FORWARD_JACOBIAN_MISMATCH')
                        break
                repair_kwargs={'adjoint_rows':fresh_adjoint}
                if self.objective_mode!='PROPULSION':
                    repair_kwargs['enforce_propulsion_improvement']=False
                # v17: endpoint repair must inherit the same parent-centred
                # 3-D scheduler-grid state trust tube as the main SCP step.
                # The TRUE physical state gate remains mandatory afterwards.
                if (bool(p2.get('repair_state_trust_enabled',True))
                        and getattr(local,'G',None) is not None):
                    repair_kwargs.update(
                        state_trust_reference_geometry=np.asarray(self.geometry(incumbent),float)[:,:3],
                        state_trust_position_m=(self._state_trust_axes_m() if (p2.get('v25_expand_xy_trust',False) or p2.get('v27_independent_state_trust',False)) else float(self._current_state_trust_position_m())),
                        state_trust_inner_factor=float(p2.get('repair_state_trust_inner_factor',1.0)))
                if getattr(self,'altitude_lock_tolerance_m',None) is not None:
                    lock_tol=float(self.altitude_lock_tolerance_m)
                    qp_factor=float(p2.get('repair_altitude_qp_inner_factor',1.0))
                    qp_tol=lock_tol*min(1.0,max(0.5,qp_factor))
                    repair_kwargs.update(
                        altitude_reference=getattr(self,'altitude_reference_boundary',None),
                        altitude_lock_tolerance_m=qp_tol)
                if bool(p2.get('repair_isac_guard_enabled',True)) and getattr(local,'G',None) is not None:
                    try:
                        ir_rows,ir_rhs=self._fixed_beam_sinr_guard_rows(
                            local,float(p2.get('repair_sinr_guard_rel_margin',0.25)))
                        if ir_rows:
                            repair_kwargs['isac_rows']=ir_rows
                            repair_kwargs['isac_rhs']=ir_rhs
                    except Exception:
                        pass
                dU,info=solve_true_endpoint_repair_qp(
                    local,self.cfg,self.scales,incumbent.Eprop,cap,self._event,
                    **repair_kwargs)
                self._event({'stage':'endpoint_repair_qp_end','iter':iteration,'trial':trial,
                             'alpha':alpha,'repair_iter':i+1,
                             'Jacobian_seconds':round(time.perf_counter()-tder,3),
                             'trigger_mode':mode,**info})
                if dU is None:
                    reasons.append(info.get('status','REPAIR_QP_FAILED'))
                    break
                if float(np.max(np.abs(dU/self.scales[None,:])))<=1e-16:
                    reasons.append('REPAIR_STEP_TOO_SMALL')
                    break
                better=None
                abort_socp_infeasible=False
                current_merit=repair_merit(physical)
                for gamma in tuple(p2.get('repair_line_search',[1.0,0.5,0.25])):
                    if not 0<gamma<=1:continue
                    Unext=Ucur+float(gamma)*dU
                    try:
                        next_rep=self.integ.run(Unext,False,guard_paths=True)
                        try:
                            corr_flat=(float(gamma)*np.asarray(dU,float)).T.reshape(-1)
                            linear_corr=np.einsum(
                                'nij,j->ni',np.asarray(local.G[:,:3,:],float),corr_flat)
                            terminal_linear_corr=(np.asarray(local.terminal_J[:3],float)
                                                  @corr_flat)
                        except Exception:
                            linear_corr=np.zeros_like(repair_linear_position_step)
                            terminal_linear_corr=np.zeros(3,float)
                        s=next_rep.stats
                        dE=float(incumbent.Eprop-next_rep.Eprop)
                        remaining=float(s['terminal_pos_error'])
                        lock_next=self._altitude_lock_metrics(next_rep)
                        speed_ok=(s['terminal_speed']<=f['terminal_speed_max']+1e-8)
                        other_flight_ok=(s['rotor_max']<=f['omega_max']+1e-8
                                         and s['alt_min']>=f['Hmin']-1e-8
                                         and s['roll_abs_max']<=f['phi_max']+1e-8
                                         and s['pitch_abs_max']<=f['theta_max']+1e-8)
                        valid_flight=(speed_ok and other_flight_ok)
                        inside_joint=bool(remaining<=inner_target and lock_next['ok'] and speed_ok)
                        merit=repair_merit(next_rep)
                        self._event({'stage':'endpoint_repair_replay','iter':iteration,
                                     'trial':trial,'alpha':alpha,'repair_iter':i+1,
                                     'gamma':gamma,'terminal_error_m':remaining,
                                     'terminal_speed_m_s':float(s['terminal_speed']),
                                     'inner_accept_target_m':inner_target,
                                     'inside_inner_target':bool(remaining<=inner_target),
                                     'altitude_lock':lock_next,
                                     'joint_repair_merit':merit,
                                     'Eprop_decrease_J':round(dE,6),
                                     'other_flight_constraints_ok':valid_flight})
                        if not other_flight_ok:
                            continue
                        if not speed_ok and not allow_speed_repair:
                            continue
                        if self.objective_mode=='PROPULSION' and dE<float(p2['epsilon_prop_J']):
                            continue
                        if inside_joint:
                            fb_next=self.isac.evaluate(self.geometry(next_rep),need_grad=False)
                            audit=self.audit(next_rep,fb_next)
                            objective_drop=dE
                            if audit['feasible'] and objective_drop>=self._objective_epsilon():
                                rratio=objective_drop/max(float(alpha)*float(qp['predicted_drop_J']),1e-9)
                                composite_diag=self._composite_repair_model_diagnostics(
                                    incumbent,next_rep,stage1_linear_position_step,
                                    repair_linear_position_step+linear_corr,
                                    stage1_linear_terminal_step,
                                    repair_linear_terminal_step+terminal_linear_corr)
                                self._event({'stage':'projected_scp_model_accounting',
                                             'iter':iteration,'trial':trial,'alpha':alpha,
                                             'raw_stage1':raw_stage1_diag,
                                             'repair_composite':composite_diag})
                                self._event({'stage':'endpoint_repair_accepted',
                                             'iter':iteration,'trial':trial,'alpha':alpha,
                                             'repair_iterations':i+1,'gamma':gamma,
                                             'elapsed_s':round(time.perf_counter()-start,3),
                                             'Eprop_decrease_J':dE,
                                             'objective_mode':self.objective_mode,
                                             'objective_decrease_J':objective_drop,
                                             'terminal_error_m':remaining,
                                             'inner_accept_target_m':inner_target,
                                             'altitude_lock':lock_next,
                                             'trigger_mode':mode})
                                return {'accepted':True,'alpha':alpha,
                                        'reason':('TRUE_ALTITUDE_ENDPOINT_REPAIR_BEMT_ISAC_ACCEPTED'
                                                  if mode=='ALTITUDE_LOCK_JOINT'
                                                  else 'TRUE_ENDPOINT_REPAIR_BEMT_ISAC_ACCEPTED'),
                                        'repair_iterations':i+1,'repair_gamma':gamma,
                                        'repair_metadata':dict({
                                            'trigger_mode':mode,
                                            'initial_terminal_error_m':float(cand.stats['terminal_pos_error']),
                                            'repair_iterations':i+1,
                                            'repair_gamma':float(gamma),
                                            'final_terminal_error_m':remaining,
                                        }, **({
                                            'initial_altitude_lock_overshoot_m':max(
                                                0.0,float(lock0.get('max_abs_fine_deviation_m',0.0))
                                                -float(lock0.get('tolerance_m') or 0.0)),
                                            'final_altitude_lock_deviation_m':float(lock_next.get('max_abs_fine_deviation_m',0.0)),
                                        } if lock0['enabled'] else {})),
                                        'raw_stage1_diagnostics':raw_stage1_diag,
                                        'composite_repair_diagnostics':composite_diag,
                                        'candidate_elapsed_s':round(time.perf_counter()-start,3),
                                        'physical_drop_J':dE,
                                        'physical_objective_drop_J':objective_drop,
                                        'objective_mode':self.objective_mode,
                                        'trust_ratio':rratio,
                                        'candidate_terminal_error':remaining,
                                        'candidate_total_energy':audit['E_total_J'],
                                        'candidate':next_rep,'controls':Unext,'audit':audit}
                            reasons.append('REPAIRED_SOCP_OR_BUDGET_INFEASIBLE')
                            if bool(p2.get('repair_abort_on_socp_infeasible',False)) and float(gamma)>=1.0-1e-12:
                                abort_socp_infeasible=True
                                break
                            continue
                        progress_tol=(float(p2.get('repair_altitude_joint_merit_tol',1e-4))
                                      if mode=='ALTITUDE_LOCK_JOINT'
                                      else float(p2.get('repair_min_progress_m',1e-4)))
                        if ((self.objective_mode!='PROPULSION' or dE>=float(p2['epsilon_prop_J']))
                                and merit < current_merit-progress_tol
                                and (better is None or merit < better[0])):
                            better=(merit,Unext,next_rep,linear_corr,terminal_linear_corr)
                    except Exception as exc:
                        self._event({'stage':'endpoint_repair_replay_rejected',
                                     'iter':iteration,'trial':trial,'alpha':alpha,
                                     'repair_iter':i+1,'gamma':gamma,
                                     'reason':f'{type(exc).__name__}: {str(exc)[:180]}'})
                if abort_socp_infeasible:
                    break
                if better is None:
                    reasons.append('NO_PHYSICALLY_IMPROVING_CORRECTION')
                    break
                _,Ucur,physical,accepted_linear_corr,accepted_terminal_corr=better
                repair_linear_position_step=repair_linear_position_step+accepted_linear_corr
                repair_linear_terminal_step=repair_linear_terminal_step+accepted_terminal_corr
                self._event({'stage':'endpoint_repair_relinearize','iter':iteration,
                             'trial':trial,'alpha':alpha,'repair_iter':i+1,
                             'trigger_mode':mode,'inner_accept_target_m':inner_target,
                             'terminal_error_m':physical.stats['terminal_pos_error'],
                             'altitude_lock':self._altitude_lock_metrics(physical),
                             'joint_repair_merit':repair_merit(physical)})
            except Exception as exc:
                reasons.append(f'{type(exc).__name__}: {str(exc)[:180]}')
                break
        self._event({'stage':'endpoint_repair_failed','iter':iteration,'trial':trial,
                     'alpha':alpha,'trigger_mode':mode,
                     'elapsed_s':round(time.perf_counter()-start,3),
                     'remaining_terminal_m':physical.stats['terminal_pos_error'],
                     'remaining_altitude_lock':self._altitude_lock_metrics(physical),
                     'reasons':reasons})
        return None

    def repair_diagnostic_candidate(self,candidate_controls,candidate_rep,incumbent_rep,
                                    *,label='diagnostic',max_terminal_trigger_m=None,
                                    parent_trust=None):
        """Repair an externally constructed improving TRUE-BEMT candidate.

        Used by v11 Vertical Perturbation diagnostics.  It deliberately reuses
        the same candidate-local repair and mandatory SOCP gate as the main P2
        solver, but may use a wider terminal trigger because the perturbation is
        an experiment rather than a normal SCP step.
        """
        p2=self.cfg['p2']
        max_terminal=float(max_terminal_trigger_m if max_terminal_trigger_m is not None
                           else p2.get('vertical_repair_max_terminal_m',6.0))
        trust=float(parent_trust if parent_trust is not None
                    else p2.get('vertical_repair_parent_trust',0.02))
        predicted=max(float(incumbent_rep.Eprop-candidate_rep.Eprop),
                      float(p2.get('epsilon_prop_J',0.05)))
        self._event({'stage':'diagnostic_candidate_repair_start','label':label,
                     'terminal_error_m':candidate_rep.stats['terminal_pos_error'],
                     'physical_drop_J':incumbent_rep.Eprop-candidate_rep.Eprop,
                     'max_terminal_trigger_m':max_terminal,'parent_trust':trust})
        return self._try_true_endpoint_repair(
            np.asarray(candidate_controls,float),candidate_rep,incumbent_rep,
            iteration=0,trial=0,alpha=1.0,trust=trust,
            qp={'predicted_drop_J':predicted,
                'incumbent_objective_J':float(incumbent_rep.Eprop),
                'objective_mode':'PROPULSION'},
            trigger_override_m=max_terminal,
            repair_mode_override='DIAGNOSTIC_VERTICAL')

    def _candidate_backtracking(self,U,step,rep,iteration,trial,trust,qp,enable_tail_fd=False,enable_true_repair=True):
        """Evaluate scaled QP steps, rejecting failures early on hard paths.

        Feasible candidates are still accepted ONLY after the complete 0.05-s
        TRUE-BEMT replay and all configured scheduler-slot physical recourse constraints.
        No physically infeasible trajectory can be accepted by an SCP model
        prediction alone.
        """
        p2=self.cfg['p2']
        factors=list(p2.get('line_search_factors',[1.,0.5,0.25,0.125]))
        attempted=0
        inserted=0
        ix=0
        max_eval=int(p2.get('max_line_search_evaluations',10))
        max_insert=int(p2.get('max_endpoint_adaptive_insertions',3))
        while ix<len(factors) and attempted<max_eval:
            alpha=float(factors[ix]);ix+=1;attempted+=1
            if not 0<alpha<=1:raise ValueError(f'Invalid line-search factor: {alpha}')
            candU=U+alpha*step
            label=f'candidate_i{iteration}_t{trial}_alpha{alpha:g}'
            self._event({'stage':'candidate_start','iter':iteration,'trial':trial,
                         'alpha':alpha,'trust':trust,'label':label})
            tc=time.perf_counter()
            tail_info=None
            try:
                cand=self.integ.run(candU,False,guard_paths=True,progress=True,
                                    progress_segments=int(p2.get('progress_segments',20)),
                                    label=label,progress_callback=self._event)
                flight_elapsed=time.perf_counter()-tc
                nonlinear_defect=None
                endpoint_pred_error=None
                if getattr(rep,'terminal_J',None) is not None and hasattr(cand,'boundary'):
                    dvector=np.asarray(step,dtype=float).T.reshape(-1)
                    q_pred=(rep.boundary[-1,:3]
                            +alpha*(rep.terminal_J[:3]@dvector))
                    nonlinear_defect=float(np.linalg.norm(cand.boundary[-1,:3]-q_pred))
                    endpoint_pred_error=float(np.linalg.norm(q_pred-np.asarray(self.cfg['scenario']['qe'])))
                self._event({'stage':'candidate_flight_completed','iter':iteration,
                             'trial':trial,'alpha':alpha,'elapsed_s':round(flight_elapsed,3),
                             'E_prop_J':round(cand.Eprop,5),
                             'endpoint_error_m':round(cand.stats['terminal_pos_error'],6),
                             'endpoint_linear_prediction_error_m':endpoint_pred_error,
                             'endpoint_nonlinear_defect_m':nonlinear_defect})
                f=self.cfg['flight'];stats=cand.stats
                flight_checks={'terminal_position':stats['terminal_pos_error']<=p2['endpoint_tol_m'],
                               'terminal_speed':stats['terminal_speed']<=f['terminal_speed_max']+1e-8,
                               'height':stats['alt_min']>=f['Hmin']-1e-8,
                               'roll':stats['roll_abs_max']<=f['phi_max']+1e-8,
                               'pitch':stats['pitch_abs_max']<=f['theta_max']+1e-8,
                               'rotor':stats['rotor_max']<=f['omega_max']+1e-8}
                if getattr(self,'altitude_lock_tolerance_m',None) is not None:
                    flight_checks['altitude_lock']=self._altitude_lock_metrics(cand)['ok']
                dec=rep.Eprop-cand.Eprop
                if self.objective_mode=='PROPULSION' and dec<p2['epsilon_prop_J']:
                    reason=f'no propulsion improvement: delta_E={dec:.5f} J'
                    self._event({'stage':'candidate_rejected','iter':iteration,'trial':trial,
                                 'alpha':alpha,'reason':reason})
                    yield {'accepted':False,'alpha':alpha,'reason':reason,
                           'candidate_elapsed_s':round(time.perf_counter()-tc,3),
                           'physical_drop_J':dec,'physical_objective_drop_J':dec,
                           'candidate_terminal_error':stats['terminal_pos_error']}
                    continue
                if not all(flight_checks.values()):
                    reason='flight constraints failed: '+str([k for k,v in flight_checks.items() if not v])
                    # v11: keep the original endpoint-only TRUE repair, and
                    # additionally allow a DIAGNOSTIC altitude-locked candidate
                    # to repair terminal position + altitude tube jointly.  No
                    # other hard flight failure (speed/Hmin/attitude/rotor) is
                    # eligible, and final TRUE-BEMT+SOCP acceptance is unchanged.
                    failed={k for k,v in flight_checks.items() if not v}
                    allow_speed_repair=bool(p2.get('repair_terminal_speed_enabled',False))
                    endpoint_only=(failed=={'terminal_position'})
                    endpoint_related=self._endpoint_related_failure_set(failed,allow_speed_only=allow_speed_repair)
                    speed_repairable=bool(allow_speed_repair and endpoint_related)
                    altitude_joint=(
                        bool(p2.get('repair_altitude_joint_enabled',True))
                        and 'altitude_lock' in failed
                        and failed.issubset({'terminal_position','altitude_lock'}))
                    if enable_true_repair and hasattr(cand,'boundary') and (endpoint_only or speed_repairable or altitude_joint):
                        repaired=self._try_true_endpoint_repair(
                            candU,cand,rep,iteration,trial,alpha,trust,qp,
                            allow_altitude_lock_failure=altitude_joint)
                        if repaired is not None:
                            rebuild,suggested,state_diag=self._physical_state_trust_rebuild(
                                rep,repaired.get('candidate'),U,repaired.get('controls'),trust)
                            if rebuild:
                                can_rebuild=(suggested is not None and
                                             float(suggested)<float(trust)*(1.0-1e-10))
                                action=('REBUILD' if can_rebuild else 'BACKTRACK_AT_TRUST_FLOOR')
                                reason=(f'PHYSICAL_STATE_TRUST_{action}_AFTER_REPAIR: '
                                        f"actual_component={state_diag.get('max_actual_component_step_m'):.6g} m, "
                                        f"tube={self._current_state_trust_position_m():.6g} m, "
                                        f"trust {trust:.6g}->{suggested:.6g}")
                                self._event({'stage':'physical_state_trust_rebuild','iter':iteration,
                                             'trial':trial,'alpha':alpha,'after_repair':True,
                                             'state_diagnostics':state_diag,'trust_before':trust,
                                             'suggested_trust':suggested,'can_rebuild':can_rebuild,
                                             'action':action})
                                yield {'accepted':False,'alpha':alpha,'reason':reason,
                                       'candidate_elapsed_s':round(time.perf_counter()-tc,3),
                                       'physical_drop_J':repaired.get('physical_drop_J'),
                                       'physical_objective_drop_J':repaired.get('physical_objective_drop_J'),
                                       'candidate_terminal_error':repaired.get('candidate_terminal_error'),
                                       'request_qp_rebuild':bool(can_rebuild),'suggested_trust':suggested,
                                       'state_diagnostics':state_diag}
                                if can_rebuild:
                                    return
                                # At the control-trust floor, rebuilding the same
                                # convex problem is a deterministic loop. Continue
                                # with smaller alpha on the current descent direction.
                                continue
                            yield repaired
                            return
                    # v15 robust globalization: if the *full* QP step exposes a
                    # gross endpoint-model defect (or a robust repair attempt
                    # still cannot recover it), rebuild the convex subproblem at
                    # a smaller control trust radius. Do NOT keep shrinking the
                    # same high-dimensional direction to alpha~1e-2.
                    if (endpoint_related and alpha==1.0
                            and bool(p2.get('model_defect_rebuild_enabled',True))):
                        defect_measure=max(float(stats['terminal_pos_error']),
                                           0.0 if nonlinear_defect is None else float(nonlinear_defect))
                        trigger=float(p2.get('model_defect_rebuild_trigger_m',3.5))
                        speed_only_failed=(allow_speed_repair and not flight_checks['terminal_speed'])
                        if np.isfinite(defect_measure) and defect_measure>=trigger:
                            suggested=self._suggest_trust_from_nonlinear_defect(trust,defect_measure)
                            if suggested < float(trust)*(1.0-1e-10):
                                reason=('NONLINEAR_MODEL_DEFECT_REBUILD: '
                                        f'defect={defect_measure:.6g} m, '
                                        f'trust {trust:.6g}->{suggested:.6g}')
                                self._event({'stage':'nonlinear_model_defect_rebuild',
                                             'iter':iteration,'trial':trial,'alpha':alpha,
                                             'terminal_error_m':stats['terminal_pos_error'],
                                             'endpoint_nonlinear_defect_m':nonlinear_defect,
                                             'defect_measure_m':defect_measure,
                                             'trust_before':trust,'suggested_trust':suggested})
                                yield {'accepted':False,'alpha':alpha,'reason':reason,
                                       'candidate_elapsed_s':round(time.perf_counter()-tc,3),
                                       'physical_drop_J':dec,'physical_objective_drop_J':dec,
                                       'candidate_terminal_error':stats['terminal_pos_error'],
                                       'request_qp_rebuild':True,
                                       'suggested_trust':suggested,
                                       'endpoint_nonlinear_defect_m':nonlinear_defect}
                                return
                        elif speed_only_failed:
                            suggested=max(float(p2['trust_min']),float(trust)*float(p2.get('speed_defect_rebuild_shrink',p2.get('shrink',0.5))))
                            if suggested < float(trust)*(1.0-1e-10):
                                reason=('NONLINEAR_SPEED_DEFECT_REBUILD: '
                                        f"speed={float(stats['terminal_speed']):.6g} m/s, "
                                        f'trust {trust:.6g}->{suggested:.6g}')
                                self._event({'stage':'nonlinear_speed_defect_rebuild',
                                             'iter':iteration,'trial':trial,'alpha':alpha,
                                             'terminal_speed_m_s':float(stats['terminal_speed']),
                                             'terminal_error_m':stats['terminal_pos_error'],
                                             'trust_before':trust,'suggested_trust':suggested})
                                yield {'accepted':False,'alpha':alpha,'reason':reason,
                                       'candidate_elapsed_s':round(time.perf_counter()-tc,3),
                                       'physical_drop_J':dec,'physical_objective_drop_J':dec,
                                       'candidate_terminal_error':stats['terminal_pos_error'],
                                       'request_qp_rebuild':True,
                                       'suggested_trust':suggested,
                                       'endpoint_nonlinear_defect_m':nonlinear_defect}
                                return
                    # A QP step can satisfy terminal *linearization* to 1e-8 m
                    # but depart by hundreds of meters on full nonlinear replay.
                    # The standard fixed alpha list ends at 0.125, far too coarse
                    # for the observed curvature. Once a full 180 s TRUE-BEMT
                    # replay is available, choose the next smaller alpha based
                    # on the observed endpoint error (quadratic-model estimate).
                    if (p2.get('adaptive_endpoint_backtracking',True)
                            and inserted<max_insert and attempted<max_eval
                            and not flight_checks['terminal_position']):
                        next_alpha=self._endpoint_adaptive_alpha(alpha,stats['terminal_pos_error'])
                        if (next_alpha is not None
                                and not any(abs(next_alpha-a)<max(1e-10,1e-4*next_alpha)
                                            for a in factors[ix:])):
                            factors.insert(ix,next_alpha)
                            inserted+=1
                            self._event({'stage':'endpoint_backtracking_auto_alpha',
                                         'iter':iteration,'trial':trial,'previous_alpha':alpha,
                                         'next_alpha':next_alpha,
                                         'physical_terminal_error_m':stats['terminal_pos_error'],
                                         'insertions':inserted})
                    # Preserve the explicit v2 optional last-60-segment Tail-FD
                    # fallback. Run it at most once per QP trial, after trying
                    # smaller ordinary steps, and only for an endpoint-only
                    # failure. This is deliberately OFF unless requested.
                    if (enable_tail_fd and alpha==factors[-1] and
                        not flight_checks['terminal_position'] and
                        all(v for k,v in flight_checks.items() if k!='terminal_position')):
                        try:
                            from .tail_fd import tail_fd_restore
                            self._event({'stage':'tail_fd_start','iter':iteration,'trial':trial,
                                         'alpha':alpha,'tail_segments':self.cfg['p2']['tail_segments']})
                            repaired,tail_info=tail_fd_restore(self.integ,cand,candU,self.cfg)
                            rrep=self.integ.run(repaired,False,guard_paths=True,
                                                progress=True,progress_segments=int(p2.get('progress_segments',20)),
                                                label=f'tail_repair_i{iteration}_t{trial}',
                                                progress_callback=self._event)
                            rdec=rep.Eprop-rrep.Eprop
                            rfb=self.isac.evaluate(self.geometry(rrep),need_grad=False)
                            ra=self.audit(rrep,rfb)
                            robj=rdec
                            if ra['feasible'] and robj>=self._objective_epsilon():
                                rratio=robj/max(alpha*qp['predicted_drop_J'],1e-9)
                                yield {'accepted':True,'alpha':alpha,'reason':'TAIL_FD_TRUE_BEMT_ISAC_ACCEPTED',
                                       'tail_fd':tail_info,
                                       'candidate_elapsed_s':round(time.perf_counter()-tc,3),
                                       'physical_drop_J':rdec,'physical_objective_drop_J':robj,
                                       'objective_mode':self.objective_mode,'trust_ratio':rratio,
                                       'candidate_terminal_error':rrep.stats['terminal_pos_error'],
                                       'candidate_total_energy':ra['E_total_J'],
                                       'candidate':rrep,'controls':repaired,'audit':ra}
                                return
                            reason+='; Tail-FD repair did not pass physical acceptance'
                        except Exception as exc:
                            reason+='; Tail-FD exception: '+str(exc)[:200]
                    self._event({'stage':'candidate_rejected','iter':iteration,'trial':trial,
                                 'alpha':alpha,'reason':reason})
                    yield {'accepted':False,'alpha':alpha,'reason':reason,
                           'candidate_elapsed_s':round(time.perf_counter()-tc,3),
                           'physical_drop_J':dec,'candidate_terminal_error':stats['terminal_pos_error']}
                    continue
                rebuild,suggested,state_diag=self._physical_state_trust_rebuild(
                    rep,cand,U,candU,trust)
                if rebuild:
                    can_rebuild=(suggested is not None and
                                 float(suggested)<float(trust)*(1.0-1e-10))
                    action=('REBUILD' if can_rebuild else 'BACKTRACK_AT_TRUST_FLOOR')
                    reason=(f'PHYSICAL_STATE_TRUST_{action}: '
                            f"actual_component={state_diag.get('max_actual_component_step_m'):.6g} m, "
                            f"tube={self._current_state_trust_position_m():.6g} m, "
                            f"trust {trust:.6g}->{suggested:.6g}")
                    self._event({'stage':'physical_state_trust_rebuild','iter':iteration,
                                 'trial':trial,'alpha':alpha,'after_repair':False,
                                 'state_diagnostics':state_diag,'trust_before':trust,
                                 'suggested_trust':suggested,'can_rebuild':can_rebuild,
                                 'action':action})
                    yield {'accepted':False,'alpha':alpha,'reason':reason,
                           'candidate_elapsed_s':round(time.perf_counter()-tc,3),
                           'physical_drop_J':dec,'physical_objective_drop_J':dec,
                           'candidate_terminal_error':stats['terminal_pos_error'],
                           'request_qp_rebuild':bool(can_rebuild),'suggested_trust':suggested,
                           'state_diagnostics':state_diag}
                    if can_rebuild:
                        return
                    continue
                tsinr=time.perf_counter()
                fb_cand=self.isac.evaluate(self.geometry(cand),need_grad=False)
                curv_diag=self._observe_sinr_curvature(
                    qp['sinr_linearization_eval'],
                    qp['sinr_linearization_JacGc'],
                    qp['sinr_linearization_JacGs'],
                    step,alpha,fb_cand,trust,source='candidate')
                self._event({'stage':'candidate_sinr_completed','iter':iteration,'trial':trial,
                             'alpha':alpha,'elapsed_s':round(time.perf_counter()-tsinr,4),
                             'sinr_ok':fb_cand.sinr_ok,
                             'min_comm_rel_margin':fb_cand.min_comm_rel_margin,
                             'min_sense_rel_margin':fb_cand.min_sense_rel_margin,
                             'sinr_curvature':curv_diag})
                aud=self.audit(cand,fb_cand)
                objective_drop=dec
                ok=bool(aud['feasible'] and objective_drop>=self._objective_epsilon())
                if ok:
                    ratio=objective_drop/max(alpha*qp['predicted_drop_J'],1e-9)
                    raw_stage1_diag=self._stage1_constraint_model_diagnostics(rep,cand,U,candU)
                    self._event({'stage':'projected_scp_model_accounting',
                                 'iter':iteration,'trial':trial,'alpha':alpha,
                                 'raw_stage1':raw_stage1_diag,'repair_composite':None})
                    yield {'accepted':True,'alpha':alpha,'reason':'TRUE_BEMT_FIXED_BEAM_SINR_ACCEPTED',
                           'candidate_elapsed_s':round(time.perf_counter()-tc,3),
                           'physical_drop_J':dec,'physical_objective_drop_J':objective_drop,
                           'objective_mode':self.objective_mode,
                           'trust_ratio':ratio,'candidate_terminal_error':stats['terminal_pos_error'],
                           'candidate_total_energy':aud['E_total_J'],
                           'raw_stage1_diagnostics':raw_stage1_diag,
                           'composite_repair_diagnostics':None,
                           'candidate':cand,'controls':candU,'audit':aud}
                    return
                failed=[k for k,v in aud['checks'].items() if not v]
                if failed:
                    reason='Fixed-beam SINR / budget constraints failed: '+str(failed)
                    if (set(failed).issubset({'sinr_comm','sinr_sense'}) and alpha==1.0
                            and bool(p2.get('sinr_curvature_rebuild_on_violation',p2.get('active_isac_rebuild_on_violation',True)))
                            and bool(curv_diag.get('changed',False))):
                        reason+='; learned SINR curvature -> rebuild QP at same trust'
                        self._event({'stage':'sinr_curvature_qp_rebuild_requested',
                                     'iter':iteration,'trial':trial,'alpha':alpha,
                                     'trust':trust,'curvature_observation':curv_diag})
                        yield {'accepted':False,'alpha':alpha,'reason':reason,
                               'candidate_elapsed_s':round(time.perf_counter()-tc,3),
                               'physical_drop_J':dec,'physical_objective_drop_J':objective_drop,
                               'objective_mode':self.objective_mode,
                               'candidate_terminal_error':stats['terminal_pos_error'],
                               'candidate_total_energy':aud['E_total_J'],
                               'request_qp_rebuild':True,'suggested_trust':trust,
                               'rebuild_same_trust':True,'active_isac_curvature':curv_diag}
                        return
                else:
                    reason=(f'no {self.objective_mode} objective improvement: '
                            f'delta_J={objective_drop:.5f} J')
                self._event({'stage':'candidate_rejected','iter':iteration,'trial':trial,
                             'alpha':alpha,'reason':reason})
                yield {'accepted':False,'alpha':alpha,'reason':reason,
                       'candidate_elapsed_s':round(time.perf_counter()-tc,3),
                       'physical_drop_J':dec,'physical_objective_drop_J':objective_drop,
                       'objective_mode':self.objective_mode,
                       'candidate_terminal_error':stats['terminal_pos_error'],
                       'candidate_total_energy':aud['E_total_J']}
            except Exception as exc:
                reason=f'{type(exc).__name__}: {str(exc)[:300]}'
                self._event({'stage':'candidate_rejected','iter':iteration,'trial':trial,
                             'alpha':alpha,'reason':reason,
                             'elapsed_s':round(time.perf_counter()-tc,3)})
                yield {'accepted':False,'alpha':alpha,'reason':reason,
                       'candidate_elapsed_s':round(time.perf_counter()-tc,3),
                       'physical_drop_J':None,'candidate_terminal_error':None}

    def run(self,U0,iterations=None,skip_fd_check=False,enable_tail_fd=False,
            restore_initial=True,baseline_rep=None,baseline_eval=None,
            enable_true_repair=None,lexicographic_reference_rep=None,
            lexicographic_reference_source=None,initial_state_trust=None):
        U=np.asarray(U0,dtype=float).copy()
        M=self.M
        if U.shape!=(M,4):raise ValueError(f'Expected ({M},4) seed')
        p2=self.cfg['p2'];trust=p2['trust_initial'];history=[];accepted=0
        self.state_trust_position_m=float(
            p2.get('state_trust_initial_m',p2.get('state_tube_position_m',1.0)))
        if p2.get('v27_independent_state_trust',False):
            incoming=initial_state_trust if p2.get('v27_trust_warmstart',False) else None
            self.v27_xy_radius_m,self.state_trust_position_m=initial_axes(p2,incoming)
        self.state_trust_position_m=self._current_state_trust_position_m()
        initial_axes_record=self._state_trust_axes_m().tolist()
        self._event({'stage':'v27_state_trust_initial','xy_m':initial_axes_record[0],'z_m':initial_axes_record[2]})
        if enable_true_repair is None:
            enable_true_repair=bool(p2.get('true_endpoint_repair_enabled',True))
        t0=time.perf_counter()
        self._event({'stage':'baseline_start','M':M,'integrator_dt_s':p2['dt_integrate']})
        if baseline_rep is None:
            baseline_rep=self.integ.run(U,False)
        if baseline_eval is None:
            baseline_eval=self.isac.evaluate(self.geometry(baseline_rep),need_grad=False)
        baseline=self.audit(baseline_rep,baseline_eval)
        lex_ref=(baseline_rep if lexicographic_reference_rep is None else lexicographic_reference_rep)
        lex_source=(lexicographic_reference_source or 'P1_INPUT_BASELINE_TRUE_BEMT')
        self.set_lexicographic_reference(lex_ref,lex_source)
        self._event({'stage':'baseline_completed','elapsed_s':round(time.perf_counter()-t0,3),
                     'E_prop_J':round(baseline_rep.Eprop,4),
                     'E_RF_J':round(self.plan.E_RF_J,4),
                     'sinr_ok':baseline_eval.sinr_ok,
                     'min_sinr_rel_margin':baseline_eval.min_sinr_rel_margin,
                     'endpoint_error_m':baseline_rep.stats['terminal_pos_error']})
        if not baseline_eval.sinr_ok:
            return U,{'status':'BASELINE_FIXED_BEAM_SINR_INFEASIBLE','accepted':0,
                      'baseline':baseline,'final':baseline,'history':[],'checked_adjoint':None},baseline_rep
        restoration={'status':'DISABLED'}
        if restore_initial and not baseline['checks']['terminal_position']:
            tres=time.perf_counter()
            self._event({'stage':'endpoint_restoration_start','error_m':baseline_rep.stats['terminal_pos_error']})
            U,restoration=self._restore_terminal(U,baseline_rep)
            self._event({'stage':'endpoint_restoration_complete','status':restoration['status'],
                         'after_m':restoration['after_m'],
                         'elapsed_s':round(time.perf_counter()-tres,3)})
            if restoration['status']!='RESTORED_FEASIBLE':
                final=self.integ.run(U,False)
                fev=self.isac.evaluate(self.geometry(final),need_grad=False)
                final_audit=self.audit(final,fev)
                return U,{'status':'INITIAL_ENDPOINT_RESTORATION_INCOMPLETE','accepted':0,
                          'baseline':baseline,'restoration':restoration,
                          'final':final_audit,'history':[],'checked_adjoint':None},final
        if iterations is None:iterations=p2['max_iter']
        fd_report=None;status='MAX_ITERATIONS'
        small_step_streak=0
        convergence_patience=max(1,int(p2.get('convergence_patience',3)))
        for it in range(iterations):
            ts=time.perf_counter()
            self._event({'stage':'scp_iteration_start','iter':it+1,'trust':trust,
                         'state_trust_position_m':self._current_state_trust_position_m(),
                         'xy_trust_radius_m':float(self._state_trust_axes_m()[0]),'z_trust_radius_m':float(self._state_trust_axes_m()[2])})
            rep=self.integ.run(U,True)
            self._event({'stage':'scp_sensitivity_complete','iter':it+1,
                         'elapsed_s':round(time.perf_counter()-ts,3)})
            geom=self.geometry(rep)
            tsinr=time.perf_counter()
            fb_eval=self.isac.evaluate(geom,need_grad=True)
            self._event({'stage':'scp_fixed_beam_sinr_grad_complete','iter':it+1,
                         'elapsed_s':round(time.perf_counter()-tsinr,4),
                         'sinr_ok':fb_eval.sinr_ok,
                         'min_sinr_rel_margin':fb_eval.min_sinr_rel_margin})
            if not fb_eval.sinr_ok:
                status='FIXED_BEAM_SINR_INFEASIBLE';break
            G=self.jac_endpoint(rep)
            if getattr(rep,'terminal_J',None) is not None:
                Jf=np.asarray(rep.terminal_J[:3],dtype=float)
                Ja=np.asarray(G[1:4],dtype=float)
                rel=float(np.linalg.norm(Ja-Jf)/max(1.,np.linalg.norm(Ja),np.linalg.norm(Jf)))
                self._event({'stage':'endpoint_adjoint_tangent_consistency','iter':it+1,
                             'relative_error':rel,'passed':rel<1e-8})
                if not np.isfinite(rel) or rel>=1e-8:
                    status='ENDPOINT_JACOBIAN_INCONSISTENT'
                    break
            if fd_report is None and not skip_fd_check:
                tfd=time.perf_counter()
                self._event({'stage':'checked_adjoint_start','iter':it+1})
                fd_report=self.directional_check(U,rep,G[0])
                self._event({'stage':'checked_adjoint_complete','iter':it+1,
                             'elapsed_s':round(time.perf_counter()-tfd,3),
                             'passed':fd_report['passed']})
                if not fd_report['passed']:
                    status='CHECKED_ADJOINT_FAILED';break
            # Paper 20 Eq. (676): chain rule grad_rho gamma = G_n^T grad_z gamma.
            JacGc=np.einsum('ni,nij->nj',fb_eval.grad_z_c,rep.G)
            JacGs=np.einsum('ni,nij->nj',fb_eval.grad_z_s,rep.G)
            total=float(rep.Eprop)+float(self.plan.Ecpu)+float(self.plan.E_RF_J)
            improved=False
            converged_this_iter=False
            for trial in range(1,int(p2.get('max_qp_trials',4))+1):
                rebuild_requested=False
                self._event({'stage':'qp_start','iter':it+1,'trial':trial,'trust':trust})
                step,qp=self._build_qp(rep,G,G[1:4],fb_eval,JacGc,JacGs,total,trust)
                self._event({'stage':'qp_end','iter':it+1,'trial':trial,
                             'status':qp['status'],'elapsed_s':qp.get('elapsed_s'),
                             'predicted_drop_J':qp.get('predicted_drop_J')})
                if step is None or qp.get('predicted_drop_J',1.)<=0:
                    row={'iter':it+1,'trial':trial,'accepted':False,'trust':trust,
                         'qp_status':qp['status'],
                         'reason':'QP_FAILURE' if step is None else 'NON_DESCENT_QP_DIRECTION'}
                    history.append(row)
                    self._event({'stage':'scp_trial_result',**row})
                    trust*=p2['shrink']
                    if trust<p2['trust_min']:break
                    continue
                for c in self._candidate_backtracking(U,step,rep,it+1,trial,trust,qp,
                                                      enable_tail_fd,enable_true_repair):
                    row={'iter':it+1,'trial':trial,'alpha':c['alpha'],
                         'accepted':c['accepted'],'trust':trust,'qp_status':qp['status'],
                         'qp_solver':qp.get('solver'),'predicted_drop_J':qp['predicted_drop_J'],
                         'physical_drop_J':c.get('physical_drop_J'),
                         'physical_objective_drop_J':c.get('physical_objective_drop_J'),
                         'objective_mode':qp.get('objective_mode',self.objective_mode),
                         'candidate_terminal_error':c.get('candidate_terminal_error'),
                         'candidate_total_energy':c.get('candidate_total_energy'),
                         'candidate_elapsed_s':c.get('candidate_elapsed_s'),
                         'trust_ratio':c.get('trust_ratio'),'reason':c['reason'],
                         'repair_metadata':c.get('repair_metadata')}
                    row['request_qp_rebuild']=bool(c.get('request_qp_rebuild',False))
                    row['suggested_trust']=c.get('suggested_trust')
                    row['parameterization']=qp.get('parameterization','FULL_FINE')
                    row['decision_variables']=qp.get('decision_variables',4*self.M)
                    row['control_groups']=qp.get('control_groups',self.M)
                    row['group_width']=qp.get('group_width',1)
                    row['active_isac_curvature_enabled']=qp.get('active_isac_curvature_enabled')
                    row['active_isac_curvature_slots']=qp.get('active_isac_curvature_slots')
                    row['active_isac_max_coeff']=qp.get('active_isac_max_coeff')
                    row['active_isac_curvature_observation']=c.get('active_isac_curvature')
                    row['endpoint_nonlinear_defect_m']=c.get('endpoint_nonlinear_defect_m')
                    row['xy_trust_radius_m']=float(self._state_trust_axes_m()[0]);row['z_trust_radius_m']=float(self._state_trust_axes_m()[2])
                    history.append(row)
                    self._event({'stage':'scp_trial_result',**row})
                    if c.get('request_qp_rebuild',False):
                        before=float(trust)
                        suggested=float(c.get('suggested_trust',trust*float(p2.get('shrink',0.5))))
                        same_trust=bool(c.get('rebuild_same_trust',False))
                        trust=(before if same_trust else
                               max(float(p2['trust_min']),min(before,suggested)))
                        rebuild_requested=True
                        self._event({'stage':'qp_rebuild_after_true_model_defect',
                                     'iter':it+1,'trial':trial,
                                     'trust_before':before,'trust_after':trust,
                                     'same_trust':same_trust,
                                     'active_isac_curvature':c.get('active_isac_curvature'),
                                     'endpoint_nonlinear_defect_m':c.get('endpoint_nonlinear_defect_m'),
                                     'candidate_terminal_error_m':c.get('candidate_terminal_error')})
                        break
                    if c['accepted']:
                        accepted_U=np.asarray(c['controls'],dtype=float)
                        actual_scaled_inf=float(np.max(np.abs((accepted_U-U)/self.scales[None,:])))
                        if p2.get('v25_direction_diagnostics',False):
                            step_diag=self._state_trust_diagnostics(rep,c['candidate'],U,accepted_U)
                            axes=self._state_trust_axes_m()
                            if step_diag.get('available'):
                                row.update(step_diag)
                                row['xy_trust_utilization']=step_diag['max_xy_component_m']/max(axes[0],1e-12)
                                row['z_trust_utilization']=step_diag['max_z_component_m']/max(axes[2],1e-12)
                            row['xy_trust_radius_m']=float(axes[0]);row['z_trust_radius_m']=float(axes[2])
                            for ch,val in enumerate(np.sqrt(np.mean(((accepted_U-U)/self.scales[None,:])**2,axis=0)),1):
                                row[f'u{ch}_scaled_rms_step']=float(val)
                        old_trust=float(trust)
                        repair_meta=c.get('repair_metadata')
                        # Tail-FD also denotes a difficult terminal model;
                        # treat it conservatively if explicitly enabled.
                        if repair_meta is None and c['reason']=='TAIL_FD_TRUE_BEMT_ISAC_ACCEPTED':
                            repair_meta={'trigger_mode':'TAIL_FD','repair_iterations':1,
                                         'initial_terminal_error_m':float(c.get('candidate_terminal_error',0.)),
                                         'repair_gamma':1.0}
                        raw_state_diag=c.get('raw_stage1_diagnostics')
                        composite_state_diag=c.get('composite_repair_diagnostics')
                        old_state_trust=float(self._current_state_trust_position_m())
                        trust,trust_reason=self._updated_trust_after_accept(
                            trust,c['trust_ratio'],c['alpha'],actual_scaled_inf,
                            repair_metadata=repair_meta,
                            raw_state_diagnostics=raw_state_diag,
                            composite_state_diagnostics=composite_state_diag,
                            state_trust_position_m=old_state_trust)
                        self._event({'stage':'scp_next_trust',
                                     'iter':it+1,'alpha':c['alpha'],
                                     'trust_before':old_trust,'trust_after':trust,
                                     'accepted_step_scaled_inf':actual_scaled_inf,
                                     'trust_update_reason':trust_reason,
                                     'repair_metadata':repair_meta,
                                     'raw_stage1_diagnostics':raw_state_diag,
                                     'composite_repair_diagnostics':composite_state_diag})
                        # V19: state-trust adaptation is driven by the raw
                        # Stage-1 model defect; repaired-composite quality is a
                        # separate guard. Never evaluate a candidate-local repair
                        # using only the parent Jacobian as V18 did.
                        state_diag=(raw_state_diag if raw_state_diag is not None
                                    else self._stage1_constraint_model_diagnostics(
                                        rep,c.get('candidate'),U,accepted_U))
                        next_state_trust,state_trust_reason=self._updated_state_trust_after_accept(
                            old_state_trust,state_diag,c.get('trust_ratio'),
                            audit=c.get('audit'),repair_metadata=repair_meta,
                            composite_diag=composite_state_diag)
                        if p2.get('v27_independent_state_trust',False):
                            before_axes=self._state_trust_axes_m()[[0,2]]
                            actual_diag=self._state_trust_diagnostics(rep,c['candidate'],U,accepted_U)
                            (next_xy,next_state_trust),reasons=update_axes(p2,before_axes,state_diag,
                                composite_state_diag,c.get('trust_ratio'),c.get('audit'),self.Pmax,repair_meta,actual_diag)
                            self.v27_xy_radius_m=float(next_xy)
                            state_trust_reason='XY:'+reasons[0]+';Z:'+reasons[1]
                            row.update(xy_trust_after_m=float(next_xy),z_trust_after_m=float(next_state_trust),
                                       xy_trust_update_reason=reasons[0],z_trust_update_reason=reasons[1])
                        self.state_trust_position_m=float(next_state_trust)
                        row['xy_trust_after_m']=float(self._state_trust_axes_m()[0]);row['z_trust_after_m']=float(self._state_trust_axes_m()[2])
                        row['state_trust_before_m']=old_state_trust
                        row['state_trust_after_m']=float(next_state_trust)
                        row['state_trust_update_reason']=state_trust_reason
                        row['state_diagnostics']=state_diag
                        row['raw_stage1_diagnostics']=raw_state_diag
                        row['composite_repair_diagnostics']=composite_state_diag
                        row['raw_constraint_model_defect_m']=(None if raw_state_diag is None else
                            raw_state_diag.get('constraint_model_defect_m'))
                        row['raw_endpoint_linearization_defect_m']=(None if raw_state_diag is None else
                            raw_state_diag.get('endpoint_linearization_defect_m'))
                        row['raw_scheduler_max_defect_m']=(None if raw_state_diag is None else
                            raw_state_diag.get('max_linearization_defect_m'))
                        row['composite_repair_model_defect_m']=(None if composite_state_diag is None else
                            composite_state_diag.get('max_composite_defect_m'))
                        row['composite_endpoint_defect_m']=(None if composite_state_diag is None else
                            composite_state_diag.get('endpoint_composite_defect_m'))
                        row['lexicographic_used']=bool(qp.get('lexicographic_used',False))
                        row['lexicographic_status']=qp.get('lexicographic_status')
                        row['lexicographic_trigger_reason']=qp.get('lexicographic_trigger_reason')
                        row['lexicographic_reference_mode']=qp.get('lexicographic_reference_mode')
                        row['stage1_max_target_away_m']=qp.get('stage1_max_target_away_m')
                        row['stage1_max_target_reference_excess_m']=qp.get('stage1_max_target_reference_excess_m')
                        row['stage2_max_target_away_m']=qp.get('stage2_max_target_away_m')
                        row['stage2_max_target_reference_excess_m']=qp.get('stage2_max_target_reference_excess_m')
                        self._event({'stage':'scp_next_state_trust','iter':it+1,
                                     'state_trust_before_m':old_state_trust,
                                     'state_trust_after_m':float(next_state_trust),
                                     'state_trust_update_reason':state_trust_reason,
                                     'xy_trust_after_m':float(self._state_trust_axes_m()[0]),
                                     'z_trust_after_m':float(self._state_trust_axes_m()[2]),
                                     'state_diagnostics':state_diag,
                                     'raw_stage1_diagnostics':raw_state_diag,
                                     'composite_repair_diagnostics':composite_state_diag,
                                     'min_sinr_rel_margin':None if c.get('audit') is None else c['audit'].get('min_sinr_rel_margin'),
                                     'lexicographic_used':bool(qp.get('lexicographic_used',False))})
                        conv_ok,conv_info=self._convergence_observation(
                            c.get('physical_objective_drop_J',c.get('physical_drop_J')),
                            qp.get('predicted_drop_J'),c.get('alpha'),repair_meta)
                        if conv_ok:
                            small_step_streak+=1
                        else:
                            small_step_streak=0
                        row['convergence_candidate']=bool(conv_ok)
                        row['convergence_small_step_streak']=int(small_step_streak)
                        row['convergence_info']=conv_info
                        self._event({'stage':'convergence_check','iter':it+1,
                                     'qualifies':bool(conv_ok),
                                     'small_step_streak':int(small_step_streak),
                                     'patience':convergence_patience,**conv_info})
                        if small_step_streak>=convergence_patience:
                            converged_this_iter=True
                        U=accepted_U;accepted+=1;improved=True
                        break
                if improved:break
                if rebuild_requested:
                    if trust<=float(p2['trust_min'])+1e-15:
                        # At the minimum trust there is no smaller local QP to
                        # rebuild; permit the next trial to use ordinary
                        # backtracking rather than multiplying below the floor.
                        trust=float(p2['trust_min'])
                    continue
                trust*=p2['shrink']
                if trust<p2['trust_min']:break
            if not improved:
                learned=int(np.sum(self.sinr_c_curvature_obs>0)+np.sum(self.sinr_s_curvature_obs>0))
                if (bool(p2.get('sinr_curvature_enabled',p2.get('active_isac_curvature_enabled',True)))
                        and learned>0 and fb_eval.min_sinr_rel_margin<=1e-3):
                    status='FIXED_BEAM_SINR_BOUNDARY_STALLED'
                    self._event({'stage':'fixed_beam_sinr_boundary_stalled','iter':it+1,
                                 'min_sinr_rel_margin':fb_eval.min_sinr_rel_margin,
                                 'learned_slots':learned,'trust':trust})
                else:
                    status='TRUST_MIN' if trust<p2['trust_min'] else 'TRUST_REJECTED_ALL'
                break
            self._event({'stage':'scp_iteration_complete','iter':it+1,
                         'elapsed_s':round(time.perf_counter()-ts,3),
                         'accepted':improved,'total_accepted':accepted,
                         'convergence_small_step_streak':int(small_step_streak)})
            if converged_this_iter:
                status='CONVERGED_SMALL_PHYSICAL_AND_MODEL_DROP'
                self._event({'stage':'scp_converged','iter':it+1,
                             'criterion':'physical+alpha_scaled_predicted drop',
                             'patience':convergence_patience,
                             'small_step_streak':int(small_step_streak)})
                break
            if trust<p2['trust_min']:
                status='TRUST_MIN';break
        tfin=time.perf_counter()
        self._event({'stage':'final_audit_start'})
        final=self.integ.run(U,False)
        last_fb=self.isac.evaluate(self.geometry(final),need_grad=False)
        final_audit=self.audit(final,last_fb)
        final_obj=float(final.Eprop)
        self._event({'stage':'final_audit_complete','elapsed_s':round(time.perf_counter()-tfin,3),
                     'feasible':final_audit['feasible'],'E_prop_J':round(final.Eprop,4),
                     'E_RF_J':round(final_audit['E_RF_J'],4),
                     'min_sinr_rel_margin':final_audit['min_sinr_rel_margin'],
                     'objective_mode':self.objective_mode,
                     'objective_J':round(final_obj,4),
                     'accepted_steps':accepted,'status':status})
        algorithm={'diagnostic_objective_mode':self.objective_mode,
                   'fixed_beam_p2':True,
                   'adaptive_state_trust_enabled':bool(p2.get('adaptive_state_trust_enabled',True)),
                   'final_state_trust_position_m':float(self._current_state_trust_position_m()),
                   'v27_initial_state_trust':{'xy_m':initial_axes_record[0],'z_m':initial_axes_record[2]},
                   'v27_final_state_trust':{'xy_m':float(self._state_trust_axes_m()[0]),'z_m':float(self._state_trust_axes_m()[2])},
                   'v27_independent_state_trust':bool(p2.get('v27_independent_state_trust',False)),
                   'lexicographic_tiebreak_enabled':bool(p2.get('lexicographic_tiebreak_enabled',True)),
                   'lexicographic_reference_mode':'P1_INPUT',
                   'lexicographic_reference_source':getattr(self,'lexicographic_reference_source',None),
                   'lexicographic_accepted_iterations':int(sum(bool(r.get('accepted')) and bool(r.get('lexicographic_used')) for r in history)),
                   'robust_endpoint_repair_enabled':bool(p2.get('repair_robust_damped_enabled',True)),
                   'model_defect_rebuild_enabled':bool(p2.get('model_defect_rebuild_enabled',True)),
                   'convergence_patience':convergence_patience,
                   'convergence_small_step_streak_final':int(small_step_streak),
                   'sinr_curvature_enabled':bool(p2.get('sinr_curvature_enabled',p2.get('active_isac_curvature_enabled',True))),
                   'sinr_curvature_learned_comm_slots':int(np.sum(self.sinr_c_curvature_obs>0)),
                   'sinr_curvature_learned_sense_slots':int(np.sum(self.sinr_s_curvature_obs>0)),
                   'sinr_curvature_max_c_coeff':float(np.max(self.sinr_c_curvature_coeff)) if len(self.sinr_c_curvature_coeff) else 0.0,
                   'sinr_curvature_max_s_coeff':float(np.max(self.sinr_s_curvature_coeff)) if len(self.sinr_s_curvature_coeff) else 0.0}
        return U,{'status':status,'accepted':accepted,'baseline':baseline,'final':final_audit,
                  'history':history,'checked_adjoint':fd_report,'restoration':restoration,
                  'algorithm':algorithm},final
