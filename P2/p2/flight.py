from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import importlib.util
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

if __package__:
    from ._numba_flight import (
        NUMBA_AVAILABLE,
        integrate_backward_cont_adjoint_nb,
        integrate_backward_cont_multi_nb,
        integrate_forward_cont_nb,
        integrate_segments_nb,
        integrate_with_safety_penalty_adjoint_nb,
        integrate_with_safety_penalty_nb,
        replay_tail_nb,
    )
else:
    import sys as _sys
    _p2_root = str(Path(__file__).resolve().parents[1])
    if _p2_root not in _sys.path:
        _sys.path.insert(0, _p2_root)
    from p2._numba_flight import (
        NUMBA_AVAILABLE,
        integrate_backward_cont_adjoint_nb,
        integrate_backward_cont_multi_nb,
        integrate_forward_cont_nb,
        integrate_segments_nb,
        integrate_with_safety_penalty_adjoint_nb,
        integrate_with_safety_penalty_nb,
        replay_tail_nb,
    )

MIX = np.array([[1,0,-2,1],[1,2,0,-1],[1,0,2,1],[1,-2,0,-1]],dtype=float)/4
SIGNS = np.array([1,-1,1,-1],dtype=float)

class BEMTRootError(RuntimeError): pass

class CandidateRejected(RuntimeError):
    """Reject a full TRUE-BEMT candidate once a hard path limit is violated."""

@dataclass
class SegmentAdjointCache:
    """Per-segment local RK4 Jacobians and unweighted safety-penalty derivatives for discrete adjoint."""
    Psi: np.ndarray        # (M, 13, 13): d x_{m+1} / d x_m
    Upsilon: np.ndarray    # (M, 13, 4):  d x_{m+1} / d u_m
    cx: np.ndarray         # (M, 13):     d Gamma_{f,m} / d x_m (unweighted by zeta^{-kappa})
    cu: np.ndarray         # (M, 4):      d Gamma_{f,m} / d u_m (unweighted by zeta^{-kappa})

def mixer(u, omega_max=640., allow_zero=False):
    om2=MIX@np.asarray(u,dtype=float)
    if np.any(om2 < (0 if allow_zero else 1e-9)) or np.any(om2 > omega_max**2+1e-5):
        raise ValueError(f'Rotor speed squared outside realizable bounds: {om2}')
    return np.sqrt(np.maximum(om2,0))

class BEMT:
    def __init__(self,cfg):
        b=cfg['bemt']; f=cfg['flight']; mot=cfg['motor']
        self.b=b; self.f=f; self.motor=mot
        self.rho=b['rho'];self.area=np.pi*b['R']**2;self.R=b['R']
        xx,ww=np.polynomial.legendre.leggauss(b['quad_n']); a=b['kappa_root']*b['R'];z=b['kappa_eff']*b['R']
        self.r=(z-a)/2*xx+(z+a)/2; self.wr=ww*(z-a)/2
        self.chord=b['kappa_chord']*b['R'];self.theta=np.arctan(b['pitch']/(2*np.pi*self.r))
        self._grid=np.linspace(1e-8,b['vi_max'],b['scan_n'])
        self.omega_hover=np.sqrt(f['mass']*f['g']/f['Ct_hover'])/2
        vih=self.positive_root(self.omega_hover,0)[0]
        Fh,Qh=self.raw(self.omega_hover,0,vih)
        self.kF=f['mass']*f['g']/(4*Fh)
        self.kQ=f['Ctau_hover']*self.omega_hover**2/Qh
        self.hover_vi=vih
        # Precomputed constants and 1D dimensionless F_tilde(lam) curve for fast
        # warm-started Newton root-finding with exact 48-pt residual verification.
        self._c0=np.ascontiguousarray(0.5*self.rho*self.chord*b['Cd0']*b['blades']*self.wr)
        self._cl0=np.ascontiguousarray(0.5*self.rho*self.chord*b['lift_slope']*b['blades']*self.wr)
        self._2rhoA=2.0*self.rho*self.area
        self._last_vi=np.full(4,vih,dtype=float)
        lam_knots=np.linspace(-1.0,1.0,4001)
        f_knots,_=self.raw(1.0,0.0,lam_knots)
        self._ftilde_spline=CubicSpline(lam_knots,f_knots)

    def reset_cache(self):
        """Reset warm-start inflow guess so every trajectory replay is deterministic."""
        self._last_vi.fill(self.hover_vi)

    def raw(self,w,va,vi):
        vi0=np.asarray(vi,dtype=float)
        ua=np.asarray(vi0)[...,None]+va
        ut=w*self.r
        U2=ut**2+ua**2
        ph=np.arctan2(ua,ut)
        cl=self.b['lift_slope']*(self.theta-ph)
        dL=0.5*self.rho*U2*self.chord*cl
        dD=0.5*self.rho*U2*self.chord*self.b['Cd0']
        F=self.b['blades']*(dL*np.cos(ph)-dD*np.sin(ph))
        Q=self.b['blades']*self.r*(dL*np.sin(ph)+dD*np.cos(ph))
        F=np.sum(F*self.wr,axis=-1);Q=np.sum(Q*self.wr,axis=-1)
        return float(F) if vi0.ndim==0 else F, float(Q) if vi0.ndim==0 else Q

    def residual(self,vi,w,va):
        F,_=self.raw(w,va,vi)
        return F-2*self.rho*self.area*vi*np.abs(va+vi)

    def positive_root(self,w,va):
        if w<=0:raise BEMTRootError('Rotor omega nonpositive')
        grid=self._grid
        R=self.residual(grid,w,va)
        crossings=np.flatnonzero(R[:-1]*R[1:]<0)
        zeros=np.flatnonzero(np.abs(R)<self.b['root_tol'])
        count=int(len(crossings)+len(zeros))
        if count!=1:
            raise BEMTRootError(f'Expected unique positive BEMT root; found {count}; omega={w:.6f}, va={va:.6f}, max_R={np.max(R):.4g}')
        if len(zeros): vi=float(grid[zeros[0]])
        else:
            j=int(crossings[0]);vi=float(brentq(lambda v:self.residual(v,w,va),grid[j],grid[j+1],xtol=1e-13,rtol=1e-13))
        res=float(self.residual(vi,w,va))
        if abs(res)>max(1e-7,10*self.b['root_tol']):raise BEMTRootError(f'BEMT residual error: {res}')
        return vi,res

    def _fast_count_unique(self,w4,va):
        """Prescreen scan_n uniqueness for va < 0 via exact dimensionless F_tilde(lam)."""
        lam=(self._grid[None,:]+va)/w4[:,None]
        if np.any(lam<-1.0) or np.any(lam>1.0):return False
        ua_g=self._grid[None,:]+va
        Rg=(w4[:,None]**2)*self._ftilde_spline(lam)-self._2rhoA*self._grid[None,:]*np.abs(ua_g)
        if np.any(np.abs(Rg)<1e-4):return False
        crossings=np.sum((Rg[:,:-1]*Rg[:,1:])<0.0,axis=1)
        return bool(np.all(crossings==1))

    def _eval_batch(self,w4,va,vi_init=None,derivatives=False):
        """Solve positive BEMT inflow root and evaluate forces/torques/power in batch."""
        w4=np.asarray(w4,dtype=float)
        if np.any(w4<=0):raise BEMTRootError('Rotor omega nonpositive')
        n=len(w4);r=self.r[None,:];w_col=w4[:,None];cd=self._c0[None,:];cl0=self._cl0[None,:]
        vi=np.full(n,self.hover_vi,dtype=float) if vi_init is None else np.asarray(vi_init,dtype=float).copy()
        ok=False
        # Check residual directly at exact quadrature; prescreen root uniqueness when va < 0.
        if va>=-1e-9 or self._fast_count_unique(w4,va):
            vi_max=float(self.b['vi_max'])
            res_tol=min(1e-13,float(self.b['root_tol']))
            for _ in range(14):
                ua=vi+va;ua_col=ua[:,None]
                ut=w_col*r;U2=ut*ut+ua_col*ua_col;U=np.sqrt(U2)
                ph=np.arctan2(ua_col,ut);cl=cl0*(self.theta[None,:]-ph)
                tF=cl*ut-cd*ua_col
                fr=np.einsum('ij,ij->i',U,tF)
                res=fr-self._2rhoA*vi*np.abs(ua)
                if np.all(np.abs(res)<=res_tol) and np.all(vi>1e-8) and np.all(vi<=vi_max):
                    ok=True;break
                dF_dua=np.einsum('ij->i',(ua_col/U)*tF-U*(cl0*(ut*ut)/U2+cd))
                dR=dF_dua-self._2rhoA*(np.abs(ua)+vi*np.sign(ua))
                if np.any(np.abs(dR)<1e-12):break
                vi=np.clip(vi-res/dR,1e-8,vi_max)
        if not ok:
            vi=np.empty(n,dtype=float);res=np.empty(n,dtype=float)
            for j in range(n):
                vi[j],res[j]=self.positive_root(float(w4[j]),float(va))
            ua_col=(vi+va)[:,None];ut=w_col*r;U2=ut*ut+ua_col*ua_col;U=np.sqrt(U2)
            ph=np.arctan2(ua_col,ut);cl=cl0*(self.theta[None,:]-ph)
            tF=cl*ut-cd*ua_col
            fr=np.einsum('ij,ij->i',U,tF)
        tQ=cl*ua_col+cd*ut
        qr=np.einsum('j,ij,ij->i',self.r,U,tQ)
        F=self.kF*fr;Q=self.kQ*qr
        m=self.motor;I=Q/m['Ktau']+m['I0'];RPM=w4*(30.0/np.pi);V=RPM/m['KV']+I*m['Rm'];P=V*I
        if not derivatives:return F,Q,P,vi,res,None
        ut_r=ut*r;ua_r_U2=(ua_col*r)/U2;ut_U2=ut/U2
        Fw_r=np.einsum('ij->i',(ut_r/U)*tF+U*(cl0*ua_r_U2*ut+cl*r))
        Fa_r=np.einsum('ij->i',(ua_col/U)*tF-U*(cl0*ut*ut_U2+cd))
        Qw_r=np.einsum('j,ij->i',self.r,(ut_r/U)*tQ+U*(cl0*ua_r_U2*ua_col+cd*r))
        Qa_r=np.einsum('j,ij->i',self.r,(ua_col/U)*tQ+U*(-cl0*ut_U2*ua_col+cl))
        ua_v=vi+va;ss=np.sign(ua_v)
        Ri=Fa_r-self._2rhoA*(np.abs(ua_v)+vi*ss)
        if np.any(np.abs(Ri)<1e-10):raise BEMTRootError('BEMT implicit derivative singular')
        viw=-Fw_r/Ri;viv=-(Fa_r-self._2rhoA*vi*ss)/Ri
        Fw=self.kF*(Fw_r+Fa_r*viw);Fv=self.kF*(Fa_r*(1.0+viv))
        Qw=self.kQ*(Qw_r+Qa_r*viw);Qv=self.kQ*(Qa_r*(1.0+viv))
        PdQ=(RPM/m['KV']+2.0*I*m['Rm'])/m['Ktau']
        Pw=(30.0/np.pi/m['KV'])*I+PdQ*Qw;Pv=PdQ*Qv
        D=np.empty((n,3,2),dtype=float)
        D[:,0,0]=Fw;D[:,0,1]=Fv;D[:,1,0]=Qw;D[:,1,1]=Qv;D[:,2,0]=Pw;D[:,2,1]=Pv
        return F,Q,P,vi,res,D

    def outputs_4(self,w4,va,derivatives=False):
        F,Q,P,vi,res,D=self._eval_batch(w4,float(va),vi_init=self._last_vi,derivatives=derivatives)
        self._last_vi=vi
        return F,Q,P,vi,res,D

    def outputs(self,w,va,derivatives=False):
        F,Q,P,vi,res,D=self._eval_batch(np.array([float(w)]),float(va),derivatives=derivatives)
        jac=None if D is None else D[0]
        return np.array([F[0],Q[0],P[0]]),float(vi[0]),float(res[0]),jac


def thrust_axis(phi,theta,psi):
    sp,cp=np.sin(phi),np.cos(phi);st,ct=np.sin(theta),np.cos(theta);ss,cs=np.sin(psi),np.cos(psi)
    b=np.array([sp*ss+st*cp*cs,st*ss*cp-sp*cs,cp*ct])
    db=np.array([[cp*ss-st*sp*cs,ct*cp*cs,sp*cs-st*cp*ss],
                 [-st*ss*sp-cp*cs,ct*ss*cp,st*cp*cs+sp*ss],
                 [-sp*ct,-cp*st,0.]])
    return b,db


class Flight:
    def __init__(self,cfg): self.cfg=cfg;self.p=cfg['flight'];self.bemt=BEMT(cfg)
    def rhs(self,x,u,grad=False):
        p=self.p; x=np.asarray(x,dtype=float);u=np.asarray(u,dtype=float)
        om=mixer(u,p['omega_max']); domdu=MIX/(2*om[:,None]);
        v=x[3:6];ph,th,ps=x[6:9];rates=x[9:12];rr,qq,zz=rates
        b,db=thrust_axis(ph,th,ps); va=float(v@b)
        F,Q,P,vi,res,D=self.bemt.outputs_4(om,va,grad)
        T=float(F.sum());omb=float(SIGNS@om)
        f=np.zeros(13);f[:3]=v
        dr=np.array(p['Cr'])*v*np.abs(v)
        force=T*b-dr;force[2]-=p['mass']*p['g']
        f[3:6]=force/p['mass'];f[6:9]=rates
        Jx,Jy,Jz=p['J'];L=p['arm'];Jm=p['Jm'];Ct=np.array(p['Ctau'])
        f[9]=(L*(F[1]-F[3])+(Jy-Jz)*qq*zz-Jm*omb*qq-Ct[0]*rr*abs(rr))/Jx
        f[10]=(L*(F[2]-F[0])+(Jz-Jx)*rr*zz+Jm*omb*rr-Ct[1]*qq*abs(qq))/Jy
        f[11]=(Q[0]-Q[1]+Q[2]-Q[3]+(Jx-Jy)*qq*rr-Ct[2]*zz*abs(zz))/Jz
        f[12]=float(P.sum())
        diagnostics={'omega':om,'va':va,'vi':vi,'root_resid':float(np.max(np.abs(res)))}
        if not grad:return f,diagnostics
        Fu=D[:,0,0,None]*domdu;Qu=D[:,1,0,None]*domdu;Pu=D[:,2,0,None]*domdu
        Fv=D[:,0,1];Qv=D[:,1,1];Pv=D[:,2,1]
        Fsumv=Fv.sum();Fsumu=Fu.sum(axis=0);Psumv=Pv.sum();vangle=v@db
        A=np.zeros((13,13));B=np.zeros((13,4));A[:3,3:6]=np.eye(3)
        A[3:6,3:6]=np.outer(b,Fsumv*b)/p['mass']-np.diag(2*np.array(p['Cr'])*abs(v)/p['mass'])
        A[3:6,6:9]=(T*db+np.outer(b,Fsumv*vangle))/p['mass']
        A[6:9,9:12]=np.eye(3)
        RV=np.array([L*(Fv[1]-Fv[3])/Jx,L*(Fv[2]-Fv[0])/Jy,float(SIGNS@Qv)/Jz])
        A[9:12,3:6]=np.outer(RV,b);A[9:12,6:9]=np.outer(RV,vangle)
        A[9,9]=-2*Ct[0]*abs(rr)/Jx;A[9,10]=((Jy-Jz)*zz-Jm*omb)/Jx;A[9,11]=(Jy-Jz)*qq/Jx
        A[10,9]=((Jz-Jx)*zz+Jm*omb)/Jy;A[10,10]=-2*Ct[1]*abs(qq)/Jy;A[10,11]=(Jz-Jx)*rr/Jy
        A[11,9]=(Jx-Jy)*qq/Jz;A[11,10]=(Jx-Jy)*rr/Jz;A[11,11]=-2*Ct[2]*abs(zz)/Jz
        A[12,3:6]=Psumv*b;A[12,6:9]=Psumv*vangle
        B[3:6]=np.outer(b,Fsumu)/p['mass'];domb=SIGNS@domdu
        B[9]=(L*(Fu[1]-Fu[3])-Jm*qq*domb)/Jx
        B[10]=(L*(Fu[2]-Fu[0])+Jm*rr*domb)/Jy
        B[11]=(SIGNS@Qu)/Jz;B[12]=Pu.sum(axis=0)
        return f,A,B,diagnostics

@dataclass
class Replay:
    controls:np.ndarray
    boundary:np.ndarray
    fine:np.ndarray
    A:np.ndarray|None
    B:np.ndarray|None
    G:np.ndarray|None
    path_J:np.ndarray|None
    terminal_J:np.ndarray|None
    stats:dict
    @property
    def Eprop(self):return float(self.boundary[-1,12])

class Integrator:
    def __init__(self,cfg):
        self.cfg=cfg;self.flight=Flight(cfg);self.M=cfg['p2']['M'];self.dt_control=cfg['p2']['dt_control'];self.dt=cfg['p2']['dt_integrate']
        if abs(self.dt_control/self.dt-round(self.dt_control/self.dt))>1e-9:raise ValueError('Integration step must divide control interval')
        self.sub=int(round(self.dt_control/self.dt))
        fcfg=cfg['flight']
        self._Cr=np.ascontiguousarray(fcfg['Cr'],dtype=float)
        self._J=np.ascontiguousarray(fcfg['J'],dtype=float)
        self._Ctau=np.ascontiguousarray(fcfg['Ctau'],dtype=float)

    def _can_use_numba(self):
        return (NUMBA_AVAILABLE and type(self.flight) is Flight and type(self.flight.bemt) is BEMT
                and 'outputs_4' not in self.flight.bemt.__dict__ and 'rhs' not in self.flight.__dict__)

    def _run_numba(self,U,om_sq,with_jac,guard_paths,progress,progress_segments,label,progress_callback):
        import time
        bemt=self.flight.bemt; fcfg=self.cfg['flight']
        tic=time.perf_counter()
        nvar=4*self.M; x=self.start().astype(float,copy=True)
        boundary=np.zeros((self.M+1,13),dtype=float); boundary[0]=x
        fine=np.zeros((self.M*self.sub+1,13),dtype=float); fine[0]=x
        if with_jac:
            Aall=np.zeros((self.M,13,13),dtype=float)
            Ball=np.zeros((self.M,13,4),dtype=float)
            S=np.zeros((13,nvar),dtype=float)
            pathJ=np.zeros((self.M+1,3,nvar),dtype=float)
            N=int(self.cfg['scenario']['N']); delta=float(self.cfg['scenario']['delta'])
            sample_idx=np.rint(np.arange(N,dtype=float)*delta/self.dt_control).astype(int)
            slot_map=np.full(self.M,-1,dtype=np.int64)
            if len(np.unique(sample_idx))==N and np.all(sample_idx>=0) and np.all(sample_idx<self.M):
                geoJ=np.zeros((N,6,nvar),dtype=float)
                has_geoJ=True
                for n,m_idx in enumerate(sample_idx):
                    slot_map[int(m_idx)]=int(n)
            else:
                geoJ=np.zeros((1,1,1),dtype=float); has_geoJ=False
        else:
            Aall=np.zeros((1,1,1),dtype=float); Ball=np.zeros((1,1,1),dtype=float)
            S=np.zeros((1,1),dtype=float); pathJ=np.zeros((1,1,1),dtype=float)
            geoJ=np.zeros((1,1,1),dtype=float); has_geoJ=False
            slot_map=np.zeros(1,dtype=np.int64)

        U_c=np.ascontiguousarray(U,dtype=float)
        vi_cache=np.full(4,bemt.hover_vi,dtype=float)
        mot=bemt.motor
        chunk=max(1,int(progress_segments)) if progress else self.M
        m0=0
        while m0<self.M:
            m1=min(self.M,m0+chunk)
            status,fm,fs,rc=integrate_segments_nb(
                m0,m1,self.M,self.sub,float(self.dt),bool(with_jac),bool(guard_paths),
                float(fcfg['Hmin']),float(fcfg['phi_max']),float(fcfg['theta_max']),
                x,U_c,vi_cache,
                boundary,fine,Aall,Ball,S,pathJ,geoJ,has_geoJ,slot_map,
                bemt.r,bemt.theta,bemt._cl0,bemt._c0,bemt._2rhoA,
                float(bemt.b['vi_max']),int(bemt.b['scan_n']),float(bemt.b['root_tol']),float(bemt.hover_vi),
                float(bemt.kF),float(bemt.kQ),
                float(mot['Ktau']),float(mot['I0']),float(mot['KV']),float(mot['Rm']),
                float(fcfg['mass']),float(fcfg['g']),
                self._Cr,self._J,float(fcfg['arm']),float(fcfg['Jm']),self._Ctau,float(fcfg['omega_max']),
            )
            if status==-1:
                raise CandidateRejected(
                    f'TRUE-BEMT failure at control segment {fm+1}/{self.M}, '
                    f't={(fm*self.sub+fs)*self.dt:.3f}s: error_code={rc}'
                )
            if status==-2:
                raise CandidateRejected(f'Non-finite state at segment {fm+1}, substep {fs+1}')
            if status==-3:
                raise CandidateRejected(
                    f'Hard path violation at segment {fm+1}/{self.M}, '
                    f't={(fm*self.sub+fs+1)*self.dt:.3f}s: '
                    f'alt={x[2]:.4f}m, roll={x[6]:.5f}, pitch={x[7]:.5f}'
                )
            if progress:
                b,_=thrust_axis(*x[6:9])
                event={'stage':'integration_progress','label':label,
                       'segment':m1,'segments_total':self.M,
                       'time_s':m1*self.dt_control,
                       'elapsed_s':round(time.perf_counter()-tic,3),
                       'alt_m':round(float(x[2]),4),
                       'roll_rad':round(float(x[6]),5),
                       'pitch_rad':round(float(x[7]),5),
                       'axial_speed_m_s':round(float(x[3:6]@b),4)}
                if progress_callback is not None:progress_callback(event)
                else:print(f"[P2] {label} TRUE-BEMT {m1}/{self.M}, "
                           f"elapsed={event['elapsed_s']}s, "
                           f"v_axial={event['axial_speed_m_s']}m/s",flush=True)
            m0=m1

        om_all=np.sqrt(np.maximum(om_sq,0.0))
        stats={'rotor_min':float(om_all.min()),'rotor_max':float(om_all.max()),
               'alt_min':float(fine[:,2].min()),
               'roll_abs_max':float(abs(fine[:,6]).max()),'pitch_abs_max':float(abs(fine[:,7]).max()),
               'terminal_pos_error':float(np.linalg.norm(x[:3]-np.asarray(self.cfg['scenario']['qe']))),
               'terminal_speed':float(np.linalg.norm(x[3:6])),'energy_J':float(x[12])}
        return Replay(
            U.copy(),boundary,fine,
            Aall if with_jac else None,
            Ball if with_jac else None,
            geoJ if (with_jac and has_geoJ) else None,
            pathJ if with_jac else None,
            S if with_jac else None,
            stats,
        )
    def start(self):
        x=np.zeros(13);sc=self.cfg['scenario'];x[:3]=sc['q0']
        # Global-config support: nonzero initial velocity/attitude/rates are optional.
        x[3:6]=np.asarray(sc.get('initial_velocity',[0.,0.,0.]),dtype=float)
        x[6:9]=np.asarray(sc.get('initial_euler',[0.,0.,0.]),dtype=float)
        x[9:12]=np.asarray(sc.get('initial_euler_rates',[0.,0.,0.]),dtype=float)
        return x
    def step(self,x,u,jac=False):
        h=self.dt;I=np.eye(13)
        if not jac:
            k1,_=self.flight.rhs(x,u);k2,_=self.flight.rhs(x+h*k1/2,u)
            k3,_=self.flight.rhs(x+h*k2/2,u);k4,_=self.flight.rhs(x+h*k3,u)
            return x+h*(k1+2*k2+2*k3+k4)/6,None,None
        k1,A1,B1,_=self.flight.rhs(x,u,True);P1=A1;Q1=B1
        k2,A2,B2,_=self.flight.rhs(x+h*k1/2,u,True);P2=A2@(I+h*P1/2);Q2=A2@(h*Q1/2)+B2
        k3,A3,B3,_=self.flight.rhs(x+h*k2/2,u,True);P3=A3@(I+h*P2/2);Q3=A3@(h*Q2/2)+B3
        k4,A4,B4,_=self.flight.rhs(x+h*k3,u,True);P4=A4@(I+h*P3);Q4=A4@(h*Q3)+B4
        return (x+h*(k1+2*k2+2*k3+k4)/6,
                I+h*(P1+2*P2+2*P3+P4)/6,
                h*(Q1+2*Q2+2*Q3+Q4)/6)
    def run(self,U,with_jac=False,*,guard_paths=False,progress=False,progress_segments=20,
            label='trajectory',progress_callback=None):
        U=np.asarray(U,dtype=float)
        if U.shape!=(self.M,4):raise ValueError(f'Expected {self.M}x4 control matrix')
        # A candidate with an unrealizable rotor input is invalid before any
        # costly BEMT integration. Do not silently clip the controls.
        om_sq=U@MIX.T
        if (not np.all(np.isfinite(U)) or np.any(om_sq<=1e-9) or
                np.any(om_sq>self.cfg['flight']['omega_max']**2+1e-5)):
            raise CandidateRejected('Rotor control-domain violation; no integration attempted')
        if self._can_use_numba():
            return self._run_numba(U,om_sq,with_jac,guard_paths,progress,progress_segments,label,progress_callback)
        import time
        if hasattr(self.flight.bemt,'reset_cache'):self.flight.bemt.reset_cache()
        tic=time.perf_counter()
        nvar=4*self.M;x=self.start();boundary=np.zeros((self.M+1,13));boundary[0]=x
        fine=np.zeros((self.M*self.sub+1,13));fine[0]=x
        Aall=np.zeros((self.M,13,13)) if with_jac else None
        Ball=np.zeros((self.M,13,4)) if with_jac else None
        pathJ=np.zeros((self.M+1,3,nvar)) if with_jac else None
        # Scheduler-geometry Jacobians are sampled at t_n=n*delta.  The old
        # implementation hard-coded N=90 and fixed scheduler/control ratios
        # control intervals; this is now fully derived from the effective config.
        geoJ=None
        scheduler_index_to_slot={}
        if with_jac:
            N=int(self.cfg['scenario']['N']);delta=float(self.cfg['scenario']['delta'])
            sample_idx=np.rint(np.arange(N,dtype=float)*delta/self.dt_control).astype(int)
            if (len(np.unique(sample_idx))==N and np.all(sample_idx>=0) and np.all(sample_idx<self.M)):
                geoJ=np.zeros((N,6,nvar))
                scheduler_index_to_slot={int(m):int(n) for n,m in enumerate(sample_idx)}
        S=np.zeros((13,nvar)) if with_jac else None
        max_omega=0.;min_omega=1e10;maxres=0.;idx=0
        for m in range(self.M):
            u=U[m];Am=np.eye(13);Bm=np.zeros((13,4))
            if with_jac and geoJ is not None and m in scheduler_index_to_slot:
                n=scheduler_index_to_slot[m]
                geoJ[n]=S[[0,1,2,6,7,8]]
            for sub_step in range(self.sub):
                try:
                    x,Ak,Bk=self.step(x,u,with_jac)
                except (BEMTRootError,ValueError,FloatingPointError,OverflowError) as exc:
                    raise CandidateRejected(
                        f'TRUE-BEMT failure at control segment {m+1}/{self.M}, '
                        f't={(m*self.sub+sub_step)*self.dt:.3f}s: {exc}'
                    ) from exc
                if not np.all(np.isfinite(x)):
                    raise CandidateRejected(f'Non-finite state at segment {m+1}, substep {sub_step+1}')
                if guard_paths:
                    ff=self.cfg['flight']
                    # These are hard path constraints: once a sampled trajectory
                    # violates one, later dynamics cannot make it feasible.
                    violation=(x[2]<ff['Hmin']-1e-8 or
                               abs(x[6])>ff['phi_max']+1e-8 or
                               abs(x[7])>ff['theta_max']+1e-8)
                    if violation:
                        raise CandidateRejected(
                            f'Hard path violation at segment {m+1}/{self.M}, '
                            f't={(m*self.sub+sub_step+1)*self.dt:.3f}s: '
                            f'alt={x[2]:.4f}m, roll={x[6]:.5f}, pitch={x[7]:.5f}'
                        )
                if with_jac:Am=Ak@Am;Bm=Ak@Bm+Bk
                idx+=1;fine[idx]=x
            boundary[m+1]=x
            omega=mixer(u,self.cfg['flight']['omega_max']);max_omega=max(max_omega,float(omega.max()));min_omega=min(min_omega,float(omega.min()))
            if with_jac:
                Aall[m]=Am;Ball[m]=Bm;S=Am@S
                for j in range(4):S[:,j*self.M+m]+=Bm[:,j]
                pathJ[m+1]=S[[2,6,7]]
            if progress and ((m+1)%max(1,int(progress_segments))==0 or m+1==self.M):
                b,_=thrust_axis(*x[6:9])
                event={'stage':'integration_progress','label':label,
                       'segment':m+1,'segments_total':self.M,
                       'time_s':(m+1)*self.dt_control,
                       'elapsed_s':round(time.perf_counter()-tic,3),
                       'alt_m':round(float(x[2]),4),
                       'roll_rad':round(float(x[6]),5),
                       'pitch_rad':round(float(x[7]),5),
                       'axial_speed_m_s':round(float(x[3:6]@b),4)}
                if progress_callback is not None:progress_callback(event)
                else:print(f"[P2] {label} TRUE-BEMT {m+1}/{self.M}, "
                           f"elapsed={event['elapsed_s']}s, "
                           f"v_axial={event['axial_speed_m_s']}m/s",flush=True)
        stats={'rotor_min':min_omega,'rotor_max':max_omega,'alt_min':float(fine[:,2].min()),
               'roll_abs_max':float(abs(fine[:,6]).max()),'pitch_abs_max':float(abs(fine[:,7]).max()),
               'terminal_pos_error':float(np.linalg.norm(x[:3]-np.asarray(self.cfg['scenario']['qe']))),
               'terminal_speed':float(np.linalg.norm(x[3:6])),'energy_J':float(x[12])}
        return Replay(U.copy(),boundary,fine,Aall,Ball,geoJ,pathJ,S,stats)

    def run_with_safety_penalty(self, U, eta_p: float = 0.0, *, with_jac: bool = True, H_ref: float | None = None):
        """Integrate 13D BEMT dynamics and simultaneously compute exact fine-grid
        continuous safety penalty (Gamma_f, A_r_f) and its gradient grad_rho(Gamma_f)
        along with terminal sensitivity S and scheduler-slot geometry Jacobians geoJ.
        """
        U = np.asarray(U, dtype=float)
        if U.shape != (self.M, 4):
            raise ValueError(f'Expected {self.M}x4 control matrix')
        om_sq = U @ MIX.T
        if (not np.all(np.isfinite(U)) or np.any(om_sq <= 1e-9) or
                np.any(om_sq > self.cfg['flight']['omega_max'] ** 2 + 1e-5)):
            raise CandidateRejected('Rotor control-domain violation; no integration attempted')

        fcfg = self.cfg['flight']
        Hmin = float(fcfg['Hmin'])
        Href = float(H_ref) if H_ref is not None else max(Hmin, 1.0)
        phi_max = float(fcfg['phi_max'])
        theta_max = float(fcfg['theta_max'])
        nvar = 4 * self.M
        x = self.start().astype(float, copy=True)
        boundary = np.zeros((self.M + 1, 13), dtype=float); boundary[0] = x
        fine = np.zeros((self.M * self.sub + 1, 13), dtype=float); fine[0] = x

        N = int(self.cfg['scenario']['N']); delta = float(self.cfg['scenario']['delta'])
        sample_idx = np.rint(np.arange(N, dtype=float) * delta / self.dt_control).astype(int)
        slot_map = np.full(self.M, -1, dtype=np.int64)
        has_geoJ = bool(with_jac and len(np.unique(sample_idx)) == N and np.all(sample_idx >= 0) and np.all(sample_idx < self.M))
        if has_geoJ:
            geoJ = np.zeros((N, 6, nvar), dtype=float)
            for n_slot, m_idx in enumerate(sample_idx):
                slot_map[int(m_idx)] = int(n_slot)
        else:
            geoJ = np.zeros((1, 1, 1), dtype=float)

        S = np.zeros((13, nvar), dtype=float) if with_jac else np.zeros((1, 1), dtype=float)
        grad_gamma_f = np.zeros(nvar, dtype=float) if with_jac else np.zeros(1, dtype=float)

        if self._can_use_numba():
            bemt = self.flight.bemt; mot = bemt.motor
            U_c = np.ascontiguousarray(U, dtype=float)
            vi_cache = np.full(4, bemt.hover_vi, dtype=float)
            status, fm, fs, rc, gamma_f, ar_f = integrate_with_safety_penalty_nb(
                self.M, self.sub, float(self.dt), bool(with_jac),
                Hmin, Href, phi_max, theta_max, float(eta_p),
                x, U_c, vi_cache,
                boundary, fine, S, geoJ, has_geoJ, slot_map, grad_gamma_f,
                bemt.r, bemt.theta, bemt._cl0, bemt._c0, bemt._2rhoA,
                float(bemt.b['vi_max']), int(bemt.b['scan_n']), float(bemt.b['root_tol']), float(bemt.hover_vi),
                float(bemt.kF), float(bemt.kQ),
                float(mot['Ktau']), float(mot['I0']), float(mot['KV']), float(mot['Rm']),
                float(fcfg['mass']), float(fcfg['g']),
                self._Cr, self._J, float(fcfg['arm']), float(fcfg['Jm']), self._Ctau, float(fcfg['omega_max']),
            )
            if status == -1:
                raise CandidateRejected(f'TRUE-BEMT failure at seg {fm+1}/{self.M}, substep {fs+1}: rc={rc}')
            if status == -2:
                raise CandidateRejected(f'Non-finite state at seg {fm+1}/{self.M}, substep {fs+1}')
        else:
            if hasattr(self.flight.bemt, 'reset_cache'):
                self.flight.bemt.reset_cache()
            Q_tot = self.M * self.sub
            T_tot = float(Q_tot) * float(self.dt)
            inv_T = 1.0 / T_tot
            gamma_f = 0.0; ar_f = 0.0
            w0 = 0.5 * float(self.dt) * inv_T
            r0 = max(0.0, (Hmin - x[2]) / Href - float(eta_p))
            r1 = max(0.0, (x[6] - phi_max) / phi_max - float(eta_p))
            r2 = max(0.0, (-x[6] - phi_max) / phi_max - float(eta_p))
            r3 = max(0.0, (x[7] - theta_max) / theta_max - float(eta_p))
            r4 = max(0.0, (-x[7] - theta_max) / theta_max - float(eta_p))
            gamma_f += w0 * (r0*r0 + r1*r1 + r2*r2 + r3*r3 + r4*r4)
            ar_f += w0 * (r0 + r1 + r2 + r3 + r4)
            idx = 0
            for m in range(self.M):
                u = U[m]; Am = np.eye(13); Bm = np.zeros((13, 4))
                p_prev = np.zeros(13); p_curr = np.zeros(4); seg_active = False
                if with_jac and has_geoJ and slot_map[m] >= 0:
                    geoJ[int(slot_map[m])] = S[[0, 1, 2, 6, 7, 8]]
                for sub_step in range(self.sub):
                    try:
                        x, Ak, Bk = self.step(x, u, with_jac)
                    except (BEMTRootError, ValueError, FloatingPointError, OverflowError) as exc:
                        raise CandidateRejected(f'TRUE-BEMT failure at seg {m+1}/{self.M}: {exc}') from exc
                    if not np.all(np.isfinite(x)):
                        raise CandidateRejected(f'Non-finite state at seg {m+1}, substep {sub_step+1}')
                    if with_jac:
                        Am = Ak @ Am; Bm = Ak @ Bm + Bk
                    idx += 1; fine[idx] = x
                    wq = (0.5 * float(self.dt) if idx == Q_tot else float(self.dt)) * inv_T
                    r0 = max(0.0, (Hmin - x[2]) / Href - float(eta_p))
                    r1 = max(0.0, (x[6] - phi_max) / phi_max - float(eta_p))
                    r2 = max(0.0, (-x[6] - phi_max) / phi_max - float(eta_p))
                    r3 = max(0.0, (x[7] - theta_max) / theta_max - float(eta_p))
                    r4 = max(0.0, (-x[7] - theta_max) / theta_max - float(eta_p))
                    if r0 > 0.0 or r1 > 0.0 or r2 > 0.0 or r3 > 0.0 or r4 > 0.0:
                        gamma_f += wq * (r0*r0 + r1*r1 + r2*r2 + r3*r3 + r4*r4)
                        ar_f += wq * (r0 + r1 + r2 + r3 + r4)
                        if with_jac:
                            seg_active = True
                            sc2 = 2.0 * wq
                            c2 = sc2 * r0 * (-1.0 / Href)
                            c6 = sc2 * (r1 - r2) / phi_max
                            c7 = sc2 * (r3 - r4) / theta_max
                            p_prev += c2 * Am[2] + c6 * Am[6] + c7 * Am[7]
                            p_curr += c2 * Bm[2] + c6 * Bm[6] + c7 * Bm[7]
                boundary[m + 1] = x
                if with_jac:
                    if seg_active:
                        grad_gamma_f += S.T @ p_prev
                        for j in range(4):
                            grad_gamma_f[j * self.M + m] += p_curr[j]
                    S = Am @ S
                    for j in range(4):
                        S[:, j * self.M + m] += Bm[:, j]

        om_all = np.sqrt(np.maximum(om_sq, 0.0))
        stats = {
            'rotor_min': float(om_all.min()), 'rotor_max': float(om_all.max()),
            'alt_min': float(fine[:, 2].min()),
            'roll_abs_max': float(abs(fine[:, 6]).max()), 'pitch_abs_max': float(abs(fine[:, 7]).max()),
            'terminal_pos_error': float(np.linalg.norm(x[:3] - np.asarray(self.cfg['scenario']['qe']))),
            'terminal_speed': float(np.linalg.norm(x[3:6])), 'energy_J': float(x[12]),
        }
        rep = Replay(
            U.copy(), boundary, fine,
            None, None,
            geoJ if has_geoJ else None,
            None,
            S if with_jac else None,
            stats,
        )
        return rep, float(gamma_f), float(ar_f), (grad_gamma_f if with_jac else None)

    def run_with_safety_penalty_adjoint(self, U, eta_p: float = 0.0, *, with_jac: bool = True, H_ref: float | None = None):
        """Integrate 13D BEMT dynamics and cache per-segment local RK4 Jacobians
        (Psi_m, Upsilon_m) and unweighted trapezoidal safety-penalty local gradients
        (cx_m, cu_m) for single-pass discrete adjoint backpropagation.

        Unlike ``run_with_safety_penalty``, this method never allocates or propagates
        the global 13 x 4M sensitivity matrix S or N x 6 x 4M geometry Jacobian geoJ.
        """
        U = np.asarray(U, dtype=float)
        if U.shape != (self.M, 4):
            raise ValueError(f'Expected {self.M}x4 control matrix')
        om_sq = U @ MIX.T
        if (not np.all(np.isfinite(U)) or np.any(om_sq <= 1e-9) or
                np.any(om_sq > self.cfg['flight']['omega_max'] ** 2 + 1e-5)):
            raise CandidateRejected('Rotor control-domain violation; no integration attempted')

        fcfg = self.cfg['flight']
        Hmin = float(fcfg['Hmin'])
        Href = float(H_ref) if H_ref is not None else max(Hmin, 1.0)
        phi_max = float(fcfg['phi_max'])
        theta_max = float(fcfg['theta_max'])
        x = self.start().astype(float, copy=True)
        boundary = np.zeros((self.M + 1, 13), dtype=float); boundary[0] = x
        fine = np.zeros((self.M * self.sub + 1, 13), dtype=float); fine[0] = x

        if with_jac:
            Psi_all = np.zeros((self.M, 13, 13), dtype=float)
            Upsilon_all = np.zeros((self.M, 13, 4), dtype=float)
            cx_all = np.zeros((self.M, 13), dtype=float)
            cu_all = np.zeros((self.M, 4), dtype=float)
        else:
            Psi_all = np.zeros((1, 1, 1), dtype=float)
            Upsilon_all = np.zeros((1, 1, 1), dtype=float)
            cx_all = np.zeros((1, 1), dtype=float)
            cu_all = np.zeros((1, 1), dtype=float)

        if self._can_use_numba():
            bemt = self.flight.bemt; mot = bemt.motor
            U_c = np.ascontiguousarray(U, dtype=float)
            vi_cache = np.full(4, bemt.hover_vi, dtype=float)
            status, fm, fs, rc, gamma_f, ar_f = integrate_with_safety_penalty_adjoint_nb(
                self.M, self.sub, float(self.dt), bool(with_jac),
                Hmin, Href, phi_max, theta_max, float(eta_p),
                x, U_c, vi_cache,
                boundary, fine, Psi_all, Upsilon_all, cx_all, cu_all,
                bemt.r, bemt.theta, bemt._cl0, bemt._c0, bemt._2rhoA,
                float(bemt.b['vi_max']), int(bemt.b['scan_n']), float(bemt.b['root_tol']), float(bemt.hover_vi),
                float(bemt.kF), float(bemt.kQ),
                float(mot['Ktau']), float(mot['I0']), float(mot['KV']), float(mot['Rm']),
                float(fcfg['mass']), float(fcfg['g']),
                self._Cr, self._J, float(fcfg['arm']), float(fcfg['Jm']), self._Ctau, float(fcfg['omega_max']),
            )
            if status == -1:
                raise CandidateRejected(f'TRUE-BEMT failure at seg {fm+1}/{self.M}, substep {fs+1}: rc={rc}')
            if status == -2:
                raise CandidateRejected(f'Non-finite state at seg {fm+1}/{self.M}, substep {fs+1}')
        else:
            if hasattr(self.flight.bemt, 'reset_cache'):
                self.flight.bemt.reset_cache()
            Q_tot = self.M * self.sub
            T_tot = float(Q_tot) * float(self.dt)
            inv_T = 1.0 / T_tot
            gamma_f = 0.0; ar_f = 0.0
            w0 = 0.5 * float(self.dt) * inv_T
            r0 = max(0.0, (Hmin - x[2]) / Href - float(eta_p))
            r1 = max(0.0, (x[6] - phi_max) / phi_max - float(eta_p))
            r2 = max(0.0, (-x[6] - phi_max) / phi_max - float(eta_p))
            r3 = max(0.0, (x[7] - theta_max) / theta_max - float(eta_p))
            r4 = max(0.0, (-x[7] - theta_max) / theta_max - float(eta_p))
            gamma_f += w0 * (r0*r0 + r1*r1 + r2*r2 + r3*r3 + r4*r4)
            ar_f += w0 * (r0 + r1 + r2 + r3 + r4)
            idx = 0
            for m in range(self.M):
                u = U[m]; Am = np.eye(13); Bm = np.zeros((13, 4))
                p_prev = np.zeros(13); p_curr = np.zeros(4)
                for sub_step in range(self.sub):
                    try:
                        x, Ak, Bk = self.step(x, u, with_jac)
                    except (BEMTRootError, ValueError, FloatingPointError, OverflowError) as exc:
                        raise CandidateRejected(f'TRUE-BEMT failure at seg {m+1}/{self.M}: {exc}') from exc
                    if not np.all(np.isfinite(x)):
                        raise CandidateRejected(f'Non-finite state at seg {m+1}, substep {sub_step+1}')
                    if with_jac:
                        Am = Ak @ Am; Bm = Ak @ Bm + Bk
                    idx += 1; fine[idx] = x
                    wq = (0.5 * float(self.dt) if idx == Q_tot else float(self.dt)) * inv_T
                    r0 = max(0.0, (Hmin - x[2]) / Href - float(eta_p))
                    r1 = max(0.0, (x[6] - phi_max) / phi_max - float(eta_p))
                    r2 = max(0.0, (-x[6] - phi_max) / phi_max - float(eta_p))
                    r3 = max(0.0, (x[7] - theta_max) / theta_max - float(eta_p))
                    r4 = max(0.0, (-x[7] - theta_max) / theta_max - float(eta_p))
                    if r0 > 0.0 or r1 > 0.0 or r2 > 0.0 or r3 > 0.0 or r4 > 0.0:
                        gamma_f += wq * (r0*r0 + r1*r1 + r2*r2 + r3*r3 + r4*r4)
                        ar_f += wq * (r0 + r1 + r2 + r3 + r4)
                        if with_jac:
                            sc2 = 2.0 * wq
                            c2 = sc2 * r0 * (-1.0 / Href)
                            c6 = sc2 * (r1 - r2) / phi_max
                            c7 = sc2 * (r3 - r4) / theta_max
                            p_prev += c2 * Am[2] + c6 * Am[6] + c7 * Am[7]
                            p_curr += c2 * Bm[2] + c6 * Bm[6] + c7 * Bm[7]
                boundary[m + 1] = x
                if with_jac:
                    Psi_all[m] = Am
                    Upsilon_all[m] = Bm
                    cx_all[m] = p_prev
                    cu_all[m] = p_curr

        om_all = np.sqrt(np.maximum(om_sq, 0.0))
        stats = {
            'rotor_min': float(om_all.min()), 'rotor_max': float(om_all.max()),
            'alt_min': float(fine[:, 2].min()),
            'roll_abs_max': float(abs(fine[:, 6]).max()), 'pitch_abs_max': float(abs(fine[:, 7]).max()),
            'terminal_pos_error': float(np.linalg.norm(x[:3] - np.asarray(self.cfg['scenario']['qe']))),
            'terminal_speed': float(np.linalg.norm(x[3:6])), 'energy_J': float(x[12]),
        }
        rep = Replay(
            U.copy(), boundary, fine,
            Psi_all if with_jac else None,
            Upsilon_all if with_jac else None,
            None,
            None,
            None,
            stats,
        )
        seg_cache = SegmentAdjointCache(Psi_all, Upsilon_all, cx_all, cu_all) if with_jac else None
        return rep, float(gamma_f), float(ar_f), seg_cache

    def run_forward_cont(self, U, eta_p: float = 0.0, *, H_ref: float | None = None):
        """Forward RK4 pass (without Jacobians) saving fine substep states for
        Continuous-Time Adjoint backpropagation and computing trapezoidal safety penalty.
        """
        U = np.asarray(U, dtype=float)
        if U.shape != (self.M, 4):
            raise ValueError(f'Expected {self.M}x4 control matrix')
        om_sq = U @ MIX.T
        if (not np.all(np.isfinite(U)) or np.any(om_sq <= 1e-9) or
                np.any(om_sq > self.cfg['flight']['omega_max'] ** 2 + 1e-5)):
            raise CandidateRejected('Rotor control-domain violation; no integration attempted')

        fcfg = self.cfg['flight']
        Hmin = float(fcfg['Hmin'])
        Href = float(H_ref) if H_ref is not None else max(Hmin, 1.0)
        phi_max = float(fcfg['phi_max'])
        theta_max = float(fcfg['theta_max'])
        x = self.start().astype(float, copy=True)
        boundary = np.zeros((self.M + 1, 13), dtype=float); boundary[0] = x
        fine = np.zeros((self.M * self.sub + 1, 13), dtype=float); fine[0] = x

        if self._can_use_numba():
            bemt = self.flight.bemt; mot = bemt.motor
            U_c = np.ascontiguousarray(U, dtype=float)
            vi_cache = np.full(4, bemt.hover_vi, dtype=float)
            status, fm, fs, rc, gamma_f, ar_f = integrate_forward_cont_nb(
                self.M, self.sub, float(self.dt),
                Hmin, Href, phi_max, theta_max, float(eta_p),
                x, U_c, vi_cache,
                boundary, fine,
                bemt.r, bemt.theta, bemt._cl0, bemt._c0, bemt._2rhoA,
                float(bemt.b['vi_max']), int(bemt.b['scan_n']), float(bemt.b['root_tol']), float(bemt.hover_vi),
                float(bemt.kF), float(bemt.kQ),
                float(mot['Ktau']), float(mot['I0']), float(mot['KV']), float(mot['Rm']),
                float(fcfg['mass']), float(fcfg['g']),
                self._Cr, self._J, float(fcfg['arm']), float(fcfg['Jm']), self._Ctau, float(fcfg['omega_max']),
            )
            if status == -1:
                raise CandidateRejected(f'TRUE-BEMT failure at seg {fm+1}/{self.M}, substep {fs+1}: rc={rc}')
            if status == -2:
                raise CandidateRejected(f'Non-finite state at seg {fm+1}/{self.M}, substep {fs+1}')
        else:
            if hasattr(self.flight.bemt, 'reset_cache'):
                self.flight.bemt.reset_cache()
            Q_tot = self.M * self.sub
            inv_T = 1.0 / (float(Q_tot) * float(self.dt))
            gamma_f = 0.0; ar_f = 0.0
            w0 = 0.5 * float(self.dt) * inv_T
            r0 = max(0.0, (Hmin - x[2]) / Href - float(eta_p))
            r1 = max(0.0, (x[6] - phi_max) / phi_max - float(eta_p))
            r2 = max(0.0, (-x[6] - phi_max) / phi_max - float(eta_p))
            r3 = max(0.0, (x[7] - theta_max) / theta_max - float(eta_p))
            r4 = max(0.0, (-x[7] - theta_max) / theta_max - float(eta_p))
            gamma_f += w0 * (r0*r0 + r1*r1 + r2*r2 + r3*r3 + r4*r4)
            ar_f += w0 * (r0 + r1 + r2 + r3 + r4)
            idx = 0
            for m in range(self.M):
                u = U[m]
                for sub_step in range(self.sub):
                    try:
                        x, _, _ = self.step(x, u, False)
                    except (BEMTRootError, ValueError, FloatingPointError, OverflowError) as exc:
                        raise CandidateRejected(f'TRUE-BEMT failure at seg {m+1}/{self.M}: {exc}') from exc
                    if not np.all(np.isfinite(x)):
                        raise CandidateRejected(f'Non-finite state at seg {m+1}, substep {sub_step+1}')
                    idx += 1; fine[idx] = x
                    wq = (0.5 * float(self.dt) if idx == Q_tot else float(self.dt)) * inv_T
                    r0 = max(0.0, (Hmin - x[2]) / Href - float(eta_p))
                    r1 = max(0.0, (x[6] - phi_max) / phi_max - float(eta_p))
                    r2 = max(0.0, (-x[6] - phi_max) / phi_max - float(eta_p))
                    r3 = max(0.0, (x[7] - theta_max) / theta_max - float(eta_p))
                    r4 = max(0.0, (-x[7] - theta_max) / theta_max - float(eta_p))
                    if r0 > 0.0 or r1 > 0.0 or r2 > 0.0 or r3 > 0.0 or r4 > 0.0:
                        gamma_f += wq * (r0*r0 + r1*r1 + r2*r2 + r3*r3 + r4*r4)
                        ar_f += wq * (r0 + r1 + r2 + r3 + r4)
                boundary[m + 1] = x

        om_all = np.sqrt(np.maximum(om_sq, 0.0))
        stats = {
            'rotor_min': float(om_all.min()), 'rotor_max': float(om_all.max()),
            'alt_min': float(fine[:, 2].min()),
            'roll_abs_max': float(abs(fine[:, 6]).max()), 'pitch_abs_max': float(abs(fine[:, 7]).max()),
            'terminal_pos_error': float(np.linalg.norm(x[:3] - np.asarray(self.cfg['scenario']['qe']))),
            'terminal_speed': float(np.linalg.norm(x[3:6])), 'energy_J': float(x[12]),
        }
        rep = Replay(U.copy(), boundary, fine, None, None, None, None, None, stats)
        return rep, float(gamma_f), float(ar_f)

    def run_backward_cont_adjoint(
        self,
        U: np.ndarray,
        fine: np.ndarray,
        grad_xM_Phi_T: np.ndarray,
        b_nodes: np.ndarray,
        *,
        eta_p: float = 0.0,
        H_ref: float | None = None,
        a_weight: float = 1.0,
        term_Lam_T: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Backward RK4 integration of the continuous-time adjoint ODE with
        SINR node jumps and optional 4-column terminal constraint adjoint.
        """
        U_c = np.ascontiguousarray(U, dtype=float)
        fine_c = np.ascontiguousarray(fine, dtype=float)
        gPhi_c = np.ascontiguousarray(grad_xM_Phi_T, dtype=float)
        bn_c = np.ascontiguousarray(b_nodes, dtype=float)
        fcfg = self.cfg['flight']
        Hmin = float(fcfg['Hmin'])
        Href = float(H_ref) if H_ref is not None else max(Hmin, 1.0)
        phi_max = float(fcfg['phi_max'])
        theta_max = float(fcfg['theta_max'])

        with_term = term_Lam_T is not None
        Lam_T_c = np.ascontiguousarray(term_Lam_T, dtype=float) if with_term else np.zeros((1, 1), dtype=float)
        grad_U_out = np.zeros((self.M, 4), dtype=float)
        grad_U_term_out = np.zeros((self.M, 4, 4), dtype=float) if with_term else np.zeros((1, 1, 1), dtype=float)

        if self._can_use_numba():
            bemt = self.flight.bemt; mot = bemt.motor
            rc = integrate_backward_cont_adjoint_nb(
                self.M, self.sub, float(self.dt),
                Hmin, Href, phi_max, theta_max, float(eta_p), float(a_weight),
                U_c, fine_c, gPhi_c, bn_c,
                grad_U_out, bool(with_term), Lam_T_c, grad_U_term_out,
                bemt.r, bemt.theta, bemt._cl0, bemt._c0, bemt._2rhoA,
                float(bemt.b['vi_max']), int(bemt.b['scan_n']), float(bemt.b['root_tol']), float(bemt.hover_vi),
                float(bemt.kF), float(bemt.kQ),
                float(mot['Ktau']), float(mot['I0']), float(mot['KV']), float(mot['Rm']),
                float(fcfg['mass']), float(fcfg['g']),
                self._Cr, self._J, float(fcfg['arm']), float(fcfg['Jm']), self._Ctau, float(fcfg['omega_max']),
            )
            if rc != 0:
                raise CandidateRejected(f'Continuous adjoint backward BEMT failure: rc={rc}')
            return grad_U_out, (grad_U_term_out if with_term else None)

        # Pure-Python fallback
        T_tot = float(self.M * self.sub) * float(self.dt)
        sc2 = 2.0 * float(a_weight) / T_tot
        h = float(self.dt); h2 = 0.5 * h; h6 = h / 6.0; h8 = h / 8.0

        def _gL(xv: np.ndarray) -> np.ndarray:
            g = np.zeros(13, dtype=float)
            r0 = max(0.0, (Hmin - xv[2]) / Href - float(eta_p))
            r1 = max(0.0, (xv[6] - phi_max) / phi_max - float(eta_p))
            r2 = max(0.0, (-xv[6] - phi_max) / phi_max - float(eta_p))
            r3 = max(0.0, (xv[7] - theta_max) / theta_max - float(eta_p))
            r4 = max(0.0, (-xv[7] - theta_max) / theta_max - float(eta_p))
            if r0 > 0.0: g[2] = sc2 * r0 * (-1.0 / Href)
            if r1 > 0.0 or r2 > 0.0: g[6] = sc2 * (r1 - r2) / phi_max
            if r3 > 0.0 or r4 > 0.0: g[7] = sc2 * (r3 - r4) / theta_max
            return g

        lam = gPhi_c + bn_c[self.M]
        Lam = Lam_T_c.copy() if with_term else None
        for m in range(self.M - 1, -1, -1):
            u = U_c[m]
            g_m = np.zeros(4, dtype=float)
            G_t = np.zeros((4, 4), dtype=float) if with_term else None
            j_end = (m + 1) * self.sub
            f_r, A_r, B_r, _ = self.flight.rhs(fine_c[j_end], u, grad=True)
            gL_r = _gL(fine_c[j_end])
            for s in range(self.sub - 1, -1, -1):
                j0 = m * self.sub + s; j1 = j0 + 1
                x0 = fine_c[j0]; x1 = fine_c[j1]
                f_l, A_l, B_l, _ = self.flight.rhs(x0, u, grad=True)
                gL_l = _gL(x0)
                x_mid = 0.5 * (x0 + x1) + h8 * (f_l - f_r)
                f_m, A_m, B_m, _ = self.flight.rhs(x_mid, u, grad=True)
                gL_m = _gL(x_mid)

                k1 = A_r.T @ lam + gL_r; l2 = lam + h2 * k1
                k2 = A_m.T @ l2 + gL_m; l3 = lam + h2 * k2
                k3 = A_m.T @ l3 + gL_m; l4 = lam + h * k3
                k4 = A_l.T @ l4 + gL_l
                g_m += h6 * (B_r.T @ lam + 2.0 * (B_m.T @ l2) + 2.0 * (B_m.T @ l3) + B_l.T @ l4)
                lam = lam + h6 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

                if with_term:
                    assert Lam is not None and G_t is not None
                    K1 = A_r.T @ Lam; L2 = Lam + h2 * K1
                    K2 = A_m.T @ L2; L3 = Lam + h2 * K2
                    K3 = A_m.T @ L3; L4 = Lam + h * K3
                    K4 = A_l.T @ L4
                    G_t += h6 * (B_r.T @ Lam + 2.0 * (B_m.T @ L2) + 2.0 * (B_m.T @ L3) + B_l.T @ L4)
                    Lam = Lam + h6 * (K1 + 2.0 * K2 + 2.0 * K3 + K4)

                f_r, A_r, B_r, gL_r = f_l, A_l, B_l, gL_l
            grad_U_out[m] = g_m
            if with_term:
                assert G_t is not None
                grad_U_term_out[m] = G_t
            if m > 0:
                lam = lam + bn_c[m]
        return grad_U_out, (grad_U_term_out if with_term else None)

    def run_backward_cont_multi(
        self,
        U: np.ndarray,
        fine: np.ndarray,
        grad_xM_Phi_T: np.ndarray,
        b_nodes: np.ndarray,
        Lam_T_mat: np.ndarray,
        b_nodes_mat: np.ndarray,
        *,
        eta_p: float = 0.0,
        H_ref: float | None = None,
        a_weight: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Single-pass continuous-time adjoint for objective col 0 and arbitrary n_cols constraints."""
        Lam_T_c = np.ascontiguousarray(Lam_T_mat, dtype=float)
        bn_mat_c = np.ascontiguousarray(b_nodes_mat, dtype=float)
        n_cols = int(Lam_T_c.shape[1]) if Lam_T_c.ndim == 2 else 0
        if n_cols <= 0:
            g0, _ = self.run_backward_cont_adjoint(
                U, fine, grad_xM_Phi_T, b_nodes, eta_p=eta_p, H_ref=H_ref, a_weight=a_weight, term_Lam_T=None
            )
            return g0, np.zeros((self.M, 4, 0), dtype=float)

        U_c = np.ascontiguousarray(U, dtype=float)
        fine_c = np.ascontiguousarray(fine, dtype=float)
        gPhi_c = np.ascontiguousarray(grad_xM_Phi_T, dtype=float)
        bn_c = np.ascontiguousarray(b_nodes, dtype=float)
        fcfg = self.cfg['flight']
        Hmin = float(fcfg['Hmin'])
        Href = float(H_ref) if H_ref is not None else max(Hmin, 1.0)
        phi_max = float(fcfg['phi_max'])
        theta_max = float(fcfg['theta_max'])

        col_active = np.zeros(n_cols, dtype=np.int64)
        for col in range(n_cols):
            if np.any(Lam_T_c[:, col] != 0.0) or np.any(bn_mat_c[self.M, :, col] != 0.0):
                col_active[col] = self.M
            else:
                nz_nodes = np.flatnonzero(np.any(bn_mat_c[:-1, :, col] != 0.0, axis=1))
                col_active[col] = int(nz_nodes[-1]) if len(nz_nodes) > 0 else 0

        grad_U_out = np.zeros((self.M, 4), dtype=float)
        grad_U_cols_out = np.zeros((self.M, 4, n_cols), dtype=float)

        if self._can_use_numba() and integrate_backward_cont_multi_nb is not None:
            bemt = self.flight.bemt; mot = bemt.motor
            rc = integrate_backward_cont_multi_nb(
                self.M, self.sub, float(self.dt),
                Hmin, Href, phi_max, theta_max, float(eta_p), float(a_weight),
                U_c, fine_c, gPhi_c, bn_c, grad_U_out,
                n_cols, Lam_T_c, bn_mat_c, col_active, grad_U_cols_out,
                bemt.r, bemt.theta, bemt._cl0, bemt._c0, bemt._2rhoA,
                float(bemt.b['vi_max']), int(bemt.b['scan_n']), float(bemt.b['root_tol']), float(bemt.hover_vi),
                float(bemt.kF), float(bemt.kQ),
                float(mot['Ktau']), float(mot['I0']), float(mot['KV']), float(mot['Rm']),
                float(fcfg['mass']), float(fcfg['g']),
                self._Cr, self._J, float(fcfg['arm']), float(fcfg['Jm']), self._Ctau, float(fcfg['omega_max']),
            )
            if rc != 0:
                raise CandidateRejected(f'Continuous multi-adjoint backward BEMT failure: rc={rc}')
            return grad_U_out, grad_U_cols_out

        # Pure-Python fallback
        T_tot = float(self.M * self.sub) * float(self.dt)
        sc2 = 2.0 * float(a_weight) / T_tot
        h = float(self.dt); h2 = 0.5 * h; h6 = h / 6.0; h8 = h / 8.0

        def _gL(xv: np.ndarray) -> np.ndarray:
            g = np.zeros(13, dtype=float)
            r0 = max(0.0, (Hmin - xv[2]) / Href - float(eta_p))
            r1 = max(0.0, (xv[6] - phi_max) / phi_max - float(eta_p))
            r2 = max(0.0, (-xv[6] - phi_max) / phi_max - float(eta_p))
            r3 = max(0.0, (xv[7] - theta_max) / theta_max - float(eta_p))
            r4 = max(0.0, (-xv[7] - theta_max) / theta_max - float(eta_p))
            if r0 > 0.0: g[2] = sc2 * r0 * (-1.0 / Href)
            if r1 > 0.0 or r2 > 0.0: g[6] = sc2 * (r1 - r2) / phi_max
            if r3 > 0.0 or r4 > 0.0: g[7] = sc2 * (r3 - r4) / theta_max
            return g

        lam = gPhi_c + bn_c[self.M]
        Lam = Lam_T_c + bn_mat_c[self.M]
        for m in range(self.M - 1, -1, -1):
            u = U_c[m]
            g_m = np.zeros(4, dtype=float)
            G_c = np.zeros((4, n_cols), dtype=float)
            active_mask = m < col_active
            j_end = (m + 1) * self.sub
            f_r, A_r, B_r, _ = self.flight.rhs(fine_c[j_end], u, grad=True)
            gL_r = _gL(fine_c[j_end])
            for s in range(self.sub - 1, -1, -1):
                j0 = m * self.sub + s; j1 = j0 + 1
                x0 = fine_c[j0]; x1 = fine_c[j1]
                f_l, A_l, B_l, _ = self.flight.rhs(x0, u, grad=True)
                gL_l = _gL(x0)
                x_mid = 0.5 * (x0 + x1) + h8 * (f_l - f_r)
                f_m, A_m, B_m, _ = self.flight.rhs(x_mid, u, grad=True)
                gL_m = _gL(x_mid)

                k1 = A_r.T @ lam + gL_r; l2 = lam + h2 * k1
                k2 = A_m.T @ l2 + gL_m; l3 = lam + h2 * k2
                k3 = A_m.T @ l3 + gL_m; l4 = lam + h * k3
                k4 = A_l.T @ l4 + gL_l
                g_m += h6 * (B_r.T @ lam + 2.0 * (B_m.T @ l2) + 2.0 * (B_m.T @ l3) + B_l.T @ l4)
                lam = lam + h6 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

                if np.any(active_mask):
                    La = Lam[:, active_mask]
                    K1 = A_r.T @ La; L2 = La + h2 * K1
                    K2 = A_m.T @ L2; L3 = La + h2 * K2
                    K3 = A_m.T @ L3; L4 = La + h * K3
                    K4 = A_l.T @ L4
                    G_c[:, active_mask] += h6 * (B_r.T @ La + 2.0 * (B_m.T @ L2) + 2.0 * (B_m.T @ L3) + B_l.T @ L4)
                    Lam[:, active_mask] = La + h6 * (K1 + 2.0 * K2 + 2.0 * K3 + K4)
                f_r, A_r, B_r, gL_r = f_l, A_l, B_l, gL_l
            grad_U_out[m] = g_m
            if np.any(active_mask):
                g_m_view = grad_U_cols_out[m]
                g_m_view[:, active_mask] = G_c[:, active_mask]
            if m > 0:
                lam = lam + bn_c[m]
                upd = m <= col_active
                if np.any(upd):
                    bn_m_view = bn_mat_c[m]
                    Lam[:, upd] += bn_m_view[:, upd]
        return grad_U_out, grad_U_cols_out

# Replay a short final interval from its already-integrated initial state,
# without repeating the first 150 seconds when doing terminal Physical FD.
def replay_tail(integ:Integrator,initial_state:np.ndarray,tail_controls:np.ndarray)->np.ndarray:
    x=np.asarray(initial_state,dtype=float).copy()
    tc=np.ascontiguousarray(tail_controls,dtype=float)
    if integ._can_use_numba() and len(tc)>0:
        bemt=integ.flight.bemt; fcfg=integ.cfg['flight']; mot=bemt.motor
        vi_cache=np.full(4,bemt.hover_vi,dtype=float)
        rc=replay_tail_nb(
            x,tc,integ.sub,float(integ.dt),vi_cache,
            bemt.r,bemt.theta,bemt._cl0,bemt._c0,bemt._2rhoA,
            float(bemt.b['vi_max']),int(bemt.b['scan_n']),float(bemt.b['root_tol']),float(bemt.hover_vi),
            float(bemt.kF),float(bemt.kQ),
            float(mot['Ktau']),float(mot['I0']),float(mot['KV']),float(mot['Rm']),
            float(fcfg['mass']),float(fcfg['g']),
            integ._Cr,integ._J,float(fcfg['arm']),float(fcfg['Jm']),integ._Ctau,float(fcfg['omega_max']),
        )
        if rc!=0:raise BEMTRootError(f'Numba tail BEMT failure: error_code={rc}')
        return x
    for u in tc:
        for _ in range(integ.sub):x,_,_=integ.step(x,u,False)
    return x
