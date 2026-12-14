from __future__ import annotations
import numpy as np
import pandas as pd

# CVXPY is only required when the P1 slot has simultaneous comm+sensing.
try:import cvxpy as cp
except ImportError:cp=None

class FixedP1:
    def __init__(self,path,cfg):
        self.cfg=cfg;self.df=pd.read_csv(path)
        n=cfg['scenario']['N'];K=len(cfg['scenario']['targets'])
        if len(self.df)!=n:raise ValueError(f'Expected {n} P1 rows, received {len(self.df)}')
        self.sensing=np.column_stack([self.df[f'sensing_{k}_bits'].to_numpy(float) for k in range(1,K+1)])
        self.offload=np.column_stack([self.df[f'offload_{k}_bits'].to_numpy(float) for k in range(1,K+1)])
        self.local=np.column_stack([self.df[f'local_{k}_bits'].to_numpy(float) for k in range(1,K+1)])
        self.times=self.df['time_start_s'].to_numpy(float)
        if not np.allclose(self.times,np.arange(n)*cfg['scenario']['delta']):
            raise ValueError(f"P1 plan time grid does not match configured scheduler delta={cfg['scenario']['delta']} s")
        if np.any(self.sensing<0) or np.any(self.offload<0) or np.any(self.local<0):raise ValueError('Negative P1 service quantities')
        if np.any((self.sensing>1e-6).sum(axis=1)>1):raise ValueError('More than one sensing target in P1 slot')
        mec=cfg['mec'];self.Ecpu=float(mec['kappa_U']*mec['FU']**2*np.sum(self.local*np.asarray(mec['nu'])[None,:]))


def rotation(phi,theta,psi):
    sp,cp_,st,ct,ss,cs=np.sin(phi),np.cos(phi),np.sin(theta),np.cos(theta),np.sin(psi),np.cos(psi)
    return np.array([[cs*ct,cs*st*sp-ss*cp_,cs*st*cp_+ss*sp],
                     [ss*ct,ss*st*sp+cs*cp_,ss*st*cp_-cs*sp],
                     [-st,ct*sp,ct*cp_]])


def _rotation_and_derivs(phi,theta,psi):
    sp,cp_=np.sin(phi),np.cos(phi);st,ct=np.sin(theta),np.cos(theta);ss,cs=np.sin(psi),np.cos(psi)
    R=np.array([[cs*ct,cs*st*sp-ss*cp_,cs*st*cp_+ss*sp],
                [ss*ct,ss*st*sp+cs*cp_,ss*st*cp_-cs*sp],
                [-st,ct*sp,ct*cp_]])
    dR_dphi=np.array([[0.,cs*st*cp_+ss*sp,-cs*st*sp+ss*cp_],
                      [0.,ss*st*cp_-cs*sp,-ss*st*sp-cs*cp_],
                      [0.,ct*cp_,-ct*sp]])
    dR_dtheta=np.array([[-cs*st,cs*ct*sp,cs*ct*cp_],
                        [-ss*st,ss*ct*sp,ss*ct*cp_],
                        [-ct,-st*sp,-st*cp_]])
    dR_dpsi=np.array([[-ss*ct,-ss*st*sp-cs*cp_,-ss*st*cp_+cs*sp],
                      [cs*ct,cs*st*sp-ss*cp_,cs*st*cp_+ss*sp],
                      [0.,0.,0.]])
    return R,(dR_dphi,dR_dtheta,dR_dpsi)

class ISAC:
    def __init__(self,cfg,plan):
        self.cfg=cfg;self.plan=plan;self.p=cfg['isac'];self.sc=cfg['scenario'];self.c=299792458.;self.lam=self.c/self.p['fc']
        self.beta=self.p['Gt']*self.p['Gb']*(self.lam/(4*np.pi*self.p['d0']))**2
        self.pref=self.p['Gt']*self.p['Gr']*self.lam**2/(4*np.pi)**3
        self.sigma_c=np.sqrt(1.380649e-23*self.p['T0']*self.p['Bc'])
        self.sigma_s=np.sqrt(1.380649e-23*self.p['T0']*self.p['Bs'])
        self.gamma_c_base_dB=float(self.p.get('gamma_c_base_dB',-2.0))
        self.gamma_s_base_dB=float(self.p.get('gamma_s_base_dB',-3.0))
        self.gamma_c_base=float(10.0**(self.gamma_c_base_dB/10.0))
        self.gamma_s_base=float(10.0**(self.gamma_s_base_dB/10.0))
        self._joint_cache={}
        self._joint_last={}

    def steering(self,q,angles,point,shape):
        direction=np.asarray(point)-q
        r=float(np.linalg.norm(direction));body=rotation(*angles).T@(direction/r)
        el=np.arctan2(body[2],np.hypot(body[0],body[1]));az=np.arctan2(body[1],body[0])
        mx=np.arange(shape[0]);my=np.arange(shape[1]);d=self.p['spacing']
        a=np.exp(-2j*np.pi*d*mx*np.cos(el)*np.cos(az))
        b=np.exp(-2j*np.pi*d*my*np.cos(el)*np.sin(az))
        return r,np.kron(b,a)

    def channels(self,geom,k):
        q=np.asarray(geom[:3]);ang=np.asarray(geom[3:]);p=self.p
        rb,a=self.steering(q,ang,self.sc['bs'],p['Mt_xy'])
        h=np.sqrt(self.beta*(p['d0']/rb)**p['alpha'])*a
        g=None
        if k is not None:
            rk,a=self.steering(q,ang,self.sc['targets'][k],p['Mt_xy'])
            mr=np.prod(p['Mr_xy']);eta=self.pref*p['rcs'][k]/rk**4
            g=np.sqrt(eta*mr)*a
        return h,g

    def threshold_details(self,n):
        """Return service-derived and final QoS-consistent SINR thresholds.

        P2 freezes the *actual* P1 service quantities.  However, whenever a
        communication or sensing service is active, the original P0 base-QoS
        lower bound must still be respected.  Therefore the recourse threshold
        is max(service-required SINR, base-QoS SINR).  An inactive service keeps
        a zero threshold, so P2 does not preserve redundant P1 activations.
        """
        delta=self.sc['delta']
        bits=float(self.plan.offload[n].sum())
        sense=self.plan.sensing[n]
        k=int(np.argmax(sense)) if np.any(sense>1e-6) else None

        gc_srv=(np.expm1(np.log(2)*bits/(delta*self.p['Bc']))
                if bits>1e-6 else 0.0)
        gs_srv=(np.expm1(np.log(2)*2*self.p['radar_pulse']*sense[k]
                         /(delta*self.p['radar_duty']))/self.p['zeta_r']
                if k is not None else 0.0)

        gc_req=max(self.gamma_c_base,float(gc_srv)) if bits>1e-6 else 0.0
        gs_req=max(self.gamma_s_base,float(gs_srv)) if k is not None else 0.0
        return {
            'target_index_0based':k,
            'offload_bits':bits,
            'sensing_bits':0.0 if k is None else float(sense[k]),
            'gamma_c_service':float(gc_srv),
            'gamma_s_service':float(gs_srv),
            'gamma_c_base':self.gamma_c_base,
            'gamma_s_base':self.gamma_s_base,
            'gamma_c_required':float(gc_req),
            'gamma_s_required':float(gs_req),
        }

    def thresholds(self,n):
        d=self.threshold_details(n)
        return d['target_index_0based'],d['gamma_c_required'],d['gamma_s_required']

    def threshold_audit(self):
        rows=[]
        for n in range(len(self.plan.times)):
            d=self.threshold_details(n)
            rows.append({
                'slot':n+1,
                'time_s':float(self.plan.times[n]),
                'sensing_target':0 if d['target_index_0based'] is None else int(d['target_index_0based'])+1,
                'offload_bits':d['offload_bits'],
                'sensing_bits':d['sensing_bits'],
                'gamma_c_service':d['gamma_c_service'],
                'gamma_c_base':d['gamma_c_base'],
                'gamma_c_required':d['gamma_c_required'],
                'gamma_s_service':d['gamma_s_service'],
                'gamma_s_base':d['gamma_s_base'],
                'gamma_s_required':d['gamma_s_required'],
            })
        return pd.DataFrame(rows)

    def _joint(self,n,hbar,gbar,gc,gs):
        if cp is None:raise RuntimeError('Install cvxpy+clarabel for joint ISAC SOCP recourse')
        # Reusing the canonicalized conic problem avoids rebuilding it for every slot/FD evaluation.
        if n not in self._joint_cache:
            M=len(hbar);hp=cp.Parameter(M,complex=True);gp=cp.Parameter(M,complex=True)
            wc=cp.Variable(M,complex=True);ws=cp.Variable(M,complex=True)
            H=cp.vdot(hp,wc);G=cp.vdot(gp,ws)
            cons=[cp.imag(H)==0,cp.real(H)>=0,cp.imag(G)==0,cp.real(G)>=0,
                  cp.norm(cp.hstack([cp.vdot(hp,ws),1]),2)<=cp.real(H)/np.sqrt(gc),
                  cp.norm(cp.hstack([cp.vdot(gp,wc),1]),2)<=cp.real(G)/np.sqrt(gs)]
            prob=cp.Problem(cp.Minimize(cp.sum_squares(cp.abs(wc))+cp.sum_squares(cp.abs(ws))),cons)
            self._joint_cache[n]=(hp,gp,prob,wc,ws)
        hp,gp,prob,wc,ws=self._joint_cache[n];hp.value=hbar;gp.value=gbar
        try:prob.solve(solver=cp.CLARABEL,verbose=False,warm_start=True)
        except Exception as e:return float('inf'),f'SOCP_ERROR:{e}'
        if prob.status not in (cp.OPTIMAL,cp.OPTIMAL_INACCURATE):return float('inf'),f'SOCP_{prob.status}'
        a=np.asarray(wc.value).reshape(-1);b=np.asarray(ws.value).reshape(-1)
        cs=abs(np.vdot(hbar,a))**2/(abs(np.vdot(hbar,b))**2+1)
        ss=abs(np.vdot(gbar,b))**2/(abs(np.vdot(gbar,a))**2+1)
        if cs<gc*(1-1e-4) or ss<gs*(1-1e-4):return float('inf'),'SOCP_PHYSICAL_SINR_FAIL'
        p_opt=float(np.vdot(a,a).real+np.vdot(b,b).real)
        pcons=prob.constraints
        try:
            lam_c=None if pcons[4].dual_value is None else float(pcons[4].dual_value)
            lam_s=None if pcons[5].dual_value is None else float(pcons[5].dual_value)
        except (TypeError,ValueError):
            lam_c=lam_s=None
        self._joint_last[n]=(np.array(hbar,dtype=complex,copy=True),np.array(gbar,dtype=complex,copy=True),
                             float(gc),float(gs),p_opt,str(prob.status),a.copy(),b.copy(),lam_c,lam_s)
        return p_opt,str(prob.status)

    def _steering_and_jac(self,q,angles,point,shape):
        direction=np.asarray(point,dtype=float)-q
        r=float(np.linalg.norm(direction));dhat=direction/r
        R,dRs=_rotation_and_derivs(*angles)
        body=R.T@dhat
        d_body=np.zeros((3,6),dtype=float)
        d_body[:,:3]=R.T@(-(np.eye(3)-np.outer(dhat,dhat))/r)
        for idx_a in range(3):
            d_body[:,3+idx_a]=dRs[idx_a].T@dhat
        mx=np.arange(shape[0]);my=np.arange(shape[1]);d=self.p['spacing']
        ax=np.exp(-2j*np.pi*d*mx*body[0]);ay=np.exp(-2j*np.pi*d*my*body[1])
        vec=np.kron(ay,ax)
        dvec_dux=np.kron(ay,(-2j*np.pi*d*mx)*ax)
        dvec_duy=np.kron((-2j*np.pi*d*my)*ay,ax)
        dvec_dz=np.outer(dvec_dux,d_body[0])+np.outer(dvec_duy,d_body[1])
        return r,direction,vec,dvec_dz

    def _channel_jacobians(self,geom_n,k):
        q=np.asarray(geom_n[:3],dtype=float);ang=np.asarray(geom_n[3:],dtype=float);p=self.p
        rb,dir_b,ab,dab_dz=self._steering_and_jac(q,ang,self.sc['bs'],p['Mt_xy'])
        sb=np.sqrt(self.beta*(p['d0']/rb)**p['alpha'])/self.sigma_c
        hb=sb*ab;dhb_dz=sb*dab_dz
        dhb_dz[:,:3]+=(0.5*p['alpha']/(rb**2)*dir_b)[None,:]*hb[:,None]
        rk,dir_k,ak,dak_dz=self._steering_and_jac(q,ang,self.sc['targets'][k],p['Mt_xy'])
        mr=np.prod(p['Mr_xy']);eta=self.pref*p['rcs'][k]/(rk**4)
        sk=np.sqrt(eta*mr)/self.sigma_s
        gb=sk*ak;dgb_dz=sk*dak_dz
        dgb_dz[:,:3]+=(2.0/(rk**2)*dir_k)[None,:]*gb[:,None]
        return hb,dhb_dz,gb,dgb_dz

    def _slot_grad_fd(self,n,geom_n):
        grad=np.zeros(6,dtype=float)
        for j in range(6):
            h=self.p['h_q'] if j<3 else self.p['h_phi']
            za=geom_n.copy();zb=za.copy();za[j]+=h;zb[j]-=h
            pa,_=self.slot(n,za);pb,_=self.slot(n,zb)
            if not np.isfinite(pa) or not np.isfinite(pb):
                raise RuntimeError(f'Physical FD recourse failed slot {n+1}, axis {j}')
            grad[j]=(pa-pb)/(2*h)
        return grad

    def slot(self,n,geom):
        k,gc,gs=self.thresholds(n)
        if not gc and not gs:return 0.,'SILENT'
        h,g=self.channels(geom,k)
        hb=h/self.sigma_c
        gb=None if g is None else g/self.sigma_s
        if gs==0: return float(gc/np.vdot(hb,hb).real),'COMM_ANALYTIC'
        if gc==0:return float(gs/np.vdot(gb,gb).real),'SENSE_ANALYTIC'
        return self._joint(n,hb,gb,gc,gs)

    def all(self,geom):
        p=np.zeros(len(geom));statuses=[]
        for n,z in enumerate(geom):p[n],s=self.slot(n,z);statuses.append(s)
        return p,statuses

    def geometry_fd(self,geom,base=None,progress_callback=None,log_every_slots=10):
        if base is None:base,_=self.all(geom)
        G=np.zeros((len(geom),6));nsolver=0
        can_analytic=(type(self) is ISAC and 'slot' not in self.__dict__)
        for n in range(len(geom)):
            if progress_callback is not None and n%max(1,int(log_every_slots))==0:
                progress_callback({'stage':'geometry_fd_progress','slot':n,
                                   'total_slots':len(geom),'recourse_evaluations':nsolver})
            k,gc,gs=self.thresholds(n)
            if gc==0 and gs==0:continue
            z_n=np.asarray(geom[n],dtype=float)
            if not can_analytic:
                G[n]=self._slot_grad_fd(n,z_n);nsolver+=12
            elif gs==0:
                p_val=float(base[n]) if np.isfinite(base[n]) else self.slot(n,z_n)[0]
                dir_b=np.asarray(self.sc['bs'],dtype=float)-z_n[:3]
                rb=float(np.linalg.norm(dir_b))
                G[n,:3]=-self.p['alpha']*p_val*dir_b/(rb**2)
            elif gc==0:
                p_val=float(base[n]) if np.isfinite(base[n]) else self.slot(n,z_n)[0]
                dir_k=np.asarray(self.sc['targets'][k],dtype=float)-z_n[:3]
                rk=float(np.linalg.norm(dir_k))
                G[n,:3]=-4.0*p_val*dir_k/(rk**2)
            else:
                hb,dhb_dz,gb,dgb_dz=self._channel_jacobians(z_n,k)
                entry=self._joint_last.get(n)
                if not (entry is not None and entry[2]==float(gc) and entry[3]==float(gs)
                        and np.allclose(entry[0],hb,rtol=1e-13,atol=1e-14)
                        and np.allclose(entry[1],gb,rtol=1e-13,atol=1e-14)):
                    self._joint(n,hb,gb,gc,gs);nsolver+=1
                    entry=self._joint_last.get(n)
                if (entry is not None and entry[5]==str(cp.OPTIMAL)
                        and entry[8] is not None and entry[9] is not None
                        and np.isfinite(entry[8]) and np.isfinite(entry[9])
                        and entry[8]>=0.0 and entry[9]>=0.0):
                    a,b,lam_c,lam_s=entry[6],entry[7],entry[8],entry[9]
                    alpha_v=np.vdot(hb,b);nc=np.sqrt(abs(alpha_v)**2+1.0)
                    beta_v=np.vdot(gb,a);ns=np.sqrt(abs(beta_v)**2+1.0)
                    dhw_c=dhb_dz.conj().T@a;dhw_s=dhb_dz.conj().T@b
                    dgw_c=dgb_dz.conj().T@a;dgw_s=dgb_dz.conj().T@b
                    G[n]=(lam_c*((np.conj(alpha_v)*dhw_s).real/nc-dhw_c.real/np.sqrt(gc))
                          +lam_s*((np.conj(beta_v)*dgw_c).real/ns-dgw_s.real/np.sqrt(gs)))
                else:
                    G[n]=self._slot_grad_fd(n,z_n);nsolver+=12
            if progress_callback is not None and ((n+1)%log_every_slots==0 or n+1==len(geom)):
                progress_callback({'stage':'geometry_fd_progress','slot':n+1,
                                   'total_slots':len(geom),'recourse_evaluations':nsolver})
        return G,nsolver
