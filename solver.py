"""Whole-slot SQP. K=5; Delta=Delta_u=1. V35 sparse QP extended with local in-slot rows."""
from continuous import *
import clarabel
from p2.sparse_sqp import SparseSQP,feedback
from p2.controls import grad_u_to_grad_r,r_to_u,u_to_r
from copy import deepcopy

def valid(rr):
    s=rr.stats
    return (s['terminal_pos_error']<=.05 and s['terminal_speed']<=.1 and s['alt_min']>=60-1e-6
          and max(s['roll_abs_max'],s['pitch_abs_max'])<=1 and s['rotor_max']<=640 and s['rotor_min']>=.64)

class Whole(SparseSQP):
    speed_fraction=.98
    def __init__(self,d):
        super().__init__(cfg,d/'p1_plan_best.csv')
        self.links=link_args(self.isac)
        self.svc=self.plan.Ecpu+self.plan.E_RF_J
        c=deepcopy(cfg)
        c['p2'].update(M=3600,dt_control=.05)
        self.finer=Integrator(c)
    def linear(self,U):
        seg=self.finer.run_with_safety_penalty_adjoint(np.repeat(U,20,axis=0))[3]
        A=seg.Psi[:,:12,:12].reshape(180,20,12,12)
        B=seg.Upsilon[:,:12].reshape(180,20,12,4)
        S=np.zeros((21,180,12,16));S[0,:,:,:12]=np.eye(12)
        for j in range(20):
            S[j+1]=A[:,j]@S[j]
            S[j+1,:,:,12:]+=B[:,j]
        S*=np.r_[self.xs,self.us]
        return S[-1,:,:,:12]/self.xs[:,None],S[-1,:,:,12:]/self.xs[:,None],S
    def merit(self,U,z,mu,derivative=True):
        eta=.1*z
        rr,path,ar=self.integ.run_forward_cont(U,eta_p=eta,H_ref=60.)
        G,H=grid(rr.fine,self.integ.sub,self.links)
        P=np.maximum(1-G-eta,0.)
        weights=np.ones(self.integ.sub+1)/self.integ.sub
        weights[[0,-1]]*=.5
        link=(P**2).sum((0,2))@weights
        ar+=P.sum((0,2))@weights
        x=rr.boundary[-1]
        q=(x[:3]-self.ev.qe)/10
        v=max(0.,x[3:6]@x[3:6]/.01-1)
        e=max(0.,(x[12]+self.svc)/70000-1)
        V=link+path+q@q+v*v+e*e
        Q=x[12]/70000+V/z+mu*z**3
        grad=None
        if derivative:
            term=np.zeros(13);term[:3]=.2*q/z;term[3:6]=400*v*x[3:6]/z;term[-1]=(1+2*e/z)/70000
            gu,_=run_backward_cont_adjoint(self.integ,U,rr.fine,term,self.links,eta_p=eta,H_ref=60.,a_weight=1/z)
            grad=np.r_[grad_u_to_grad_r(gu,640),-V/z**2-.2*ar/z+3*mu*z*z]
        return Q,grad,dict(U=U,rep=rr,fb=None,zeta=z,V=V,G=G,H=H)
    def _qp(self, data, gradient, A, B, mu, trust, buffers):
        M, xs, p = self.M, self.xs, self.p
        x, fb, zeta = data['rep'].boundary, data['fb'], data['zeta']
        # y = [scaled dx_1,...,dx_M, scaled du_0,...,du_(M-1), dzeta/zeta].
        n = 16*M+1
        ix = sp.eye(n,format='csr')
        X, D = ix[:12*M], ix[12*M:-1]
        dyn = X - sp.block_diag(B,format='csr') @ D
        if M > 1:
            dyn -= sp.vstack([sp.csr_matrix((12,n)),sp.block_diag(A[1:]) @ X[:-12]])
        eq = sp.vstack([dyn,X[-12:-9]])
        beq = np.r_[np.zeros(12*M), (self.ev.qe-x[-1,:3])/xs[:3]]
        # Positive diagonal metric on increments only. No smoothing cost in the objective.
        g = np.zeros(n)
        g[12*M:-1] = (gradient[:-1].reshape(M,4) @ self.mix).ravel()
        g[-1] = gradient[-1]*zeta
        g *= self.ev.Emax
        h = np.r_[np.tile([.015,.015,.02, 4.,4.,1., 2.,2.,.04, .4,.4,.04],M),
                  np.tile([.32,.05,.05,.02],M),
                  max(.00001,self.ev.Emax*(mu*p.theta_p*(p.theta_p-1)*zeta**p.theta_p +
                       p.kappa*(p.kappa+1)*zeta**(-p.kappa)*data['V']))]
        hi = np.tile([2,2,2, 2,2,2, 1,1,1, 2,2,2],(M,1))*trust
        lo = -hi.copy()
        f = self.cfg['flight']
        height = x[1:,2]-f['Hmin']
        # Leave clearance for sub-second dips. Do not force the terminal target up.
        guard = np.minimum(.025,height + .2*trust)
        guard[-1] = 0.
        lo[:,2] = np.maximum(lo[:,2],(guard-height)/xs[2])
        for k,key in [(6,'phi_max'),(7,'theta_max')]:
            hi[:,k] = np.minimum(hi[:,k],(f[key]-x[1:,k])/xs[k])
            lo[:,k] = np.maximum(lo[:,k],(-f[key]-x[1:,k])/xs[k])
        box = np.full(4*M,2*trust)
        rows = [ix,-ix]
        rhs = [np.r_[hi.ravel(),box,min(1.,p.zeta_max/zeta-1)],
               np.r_[-lo.ravel(),box,1-p.zeta_min/zeta]]
        rot = sp.kron(sp.eye(M),self.mix,format='csr') @ D
        r = u_to_r(data['U'],self.ev.omega_max).ravel()
        rows.extend([rot,-rot])
        rhs.extend([1-r,r-p.r_min])
        a = self.facets[:,:3]
        rows.append(sp.csr_matrix(a*xs[3:6]) @ X[-9:-6])
        rhs.append(-self.facets[:,3]*self.ev.v_T_max*self.speed_fraction - a @ x[-1,3:6])
        # Each row couples the slot's initial state and its constant input.
        G,H,S=data['grid']
        i,j,l=np.where(G<1e8)
        margin=G[i,j,l]-1
        target=np.minimum(.85*np.maximum(margin,0.)+.0005*trust,buffers[i,j,l])
        vals=-np.einsum('ij,ijk->ik',H[i,j,l],S[j,i][:,[0,1,2,6,7,8]])
        vals[i==0,:12]=0.
        cols=np.c_[np.maximum(i[:,None]-1,0)*12+np.arange(12),12*M+i[:,None]*4+np.arange(4)]
        rows.append(sp.coo_matrix((vals.ravel(),(np.arange(len(i)).repeat(16),cols.ravel())),shape=(len(i),n)))
        rhs.append(margin-target)
        mat = sp.vstack([eq,*rows],format='csc')
        b = np.concatenate([beq,*rhs])
        cones = [clarabel.ZeroConeT(len(beq)),clarabel.NonnegativeConeT(len(b)-len(beq))]
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.max_iter = int(self.cfg['p2'].get('clarabel_max_iter',200))
        settings.tol_gap_rel = 1e-9
        H,g,mat = self._metric(h,g,mat,data)
        sol = clarabel.DefaultSolver(H,g,mat,b,cones,settings).solve()
        if str(sol.status) not in ('Solved','AlmostSolved'):
            return None,str(sol.status)
        y = np.asarray(sol.x)[:n]
        return (y[:12*M].reshape(M,12),y[12*M:-1].reshape(M,4),y[-1],float(g[:n]@y)),str(sol.status)


    def optimize(self,U,d):
        z=.1;trust=.8
        buf=np.full((180,21,2),.004)
        archive=[(replay(U).Eprop,U)]
        hist=[]
        for mu in [10.,100.,1000.]:
            for it in range(10):
                q,g,data=self.merit(U,z,mu)
                A,B,S=self.linear(U)
                data['grid']=data['G'],data['H'],S
                step,status=self._qp(data,g,A,B,mu,trust,buf)
                if step is None:
                    print('QP',status);break
                K=feedback(A,B);accepted=0.
                for alpha in (1.,.5,.25,.125,.0625,.03125,.015625):
                    try:
                        y=self._rollout(data,step,K,alpha)
                        uu=r_to_u(y[:-1].reshape(180,4),640)
                        qt,_,trial=self.merit(uu,y[-1],mu,False)
                    except (CandidateRejected,RuntimeError,ValueError):
                        continue
                    rr=trial['rep']
                    if trial['G'].min()<1-1e-8:
                        buf=np.maximum(buf,np.minimum(.12,1.2*(1-trial['G'])))
                        continue
                    if valid(rr) and rr.Eprop+self.svc<=70000 and qt<q+1e-4*alpha*min(0.,step[-1])/70000:
                        U,z=uu,y[-1];accepted=alpha
                        archive.append((rr.Eprop,U))
                        break
                hist.append(dict(mu=mu,it=it,alpha=accepted,zeta=z,E=archive[-1][0],trust=trust))
                trust=np.clip(trust*(1.35 if accepted>=.5 else .5),.01,1.5)
                if (not accepted and trust<=.01) or (accepted and abs(step[-1])<.005):break
            print('P2',mu,len(archive)-1,archive[-1][0],flush=True)
        pd.DataFrame(hist).to_csv(d/'sqp.csv',index=False)
        for energy,uu in sorted(archive,key=lambda a:a[0]):
            for J in (20,40,80,160,320):
                rr=replay(uu,J)
                if not valid(rr) or grid(rr.fine,J,self.links)[0].min()<1-1e-6:break
            else:return uu
        raise ValueError('no audited candidate')
