"""Independent P0 replay, including causal queue simulation and capacity integrals."""
from joint import *
def verify(row,save=False):
    plan=paths.root/row.plan; U=np.load(paths.p2(row['round'])/'U.npy')
    sol=Whole(plan)
    z=dict(np.load(plan/'p1_plan_best.npz'))
    S,L,O,B=[z[k] for k in ('sensing_bits','local_bits','offload_bits','bs_bits')]
    assert min(m.min() for m in [S,L,O,B])>=-1e-7
    assert np.all(np.isin(z['c'],[0,1])) and np.all(np.isin(z['kappa'],range(6)))
    for x,key,lim in [(S,'kappa',5e5*np.log2(1+120*10**(-.3))),(L,'uav_cpu_target',1e6),(B,'bs_cpu_target',1e7)]:
        sel=z[key][:,None]==np.arange(1,6)
        assert (x<=lim*sel+1e-5).all()
    assert (O.sum(1)<=z['c']*1e7*np.log2(1+10**(-.2))+1e-5).all()
    qu=np.cumsum(np.vstack([np.zeros(5),S-L-O]),axis=0)
    qb=np.cumsum(np.vstack([np.zeros(5),O-B]),axis=0)
    done=np.cumsum(L+B,axis=0)
    assert np.min(qu[:-1]-L-O)>=-1e-3 and np.min(qb[:-1]-B)>=-1e-3
    assert abs(S.sum(0)-7e7).max()<1e-3 and np.min(done[-1])>=7e7-70
    times=(done>=7e7-70).argmax(0)+1
    assert abs(row['T']-times.mean())<1e-7
    assert abs(qu[:-1]-z['Q_U_start']).max()<1e-3 and abs(qb[:-1]-z['Q_B_start']).max()<1e-3
    assert np.max(abs(done+qu[1:]+qb[1:]-np.cumsum(S,axis=0)))<1e-3
    rf=sol.plan.p_rf_w
    assert rf.max()<=1+1e-8
    assert abs(row.RF-rf.sum())<1e-6 and abs(row.CPU-L.sum()*1e-7)<1e-6
    primary=replay(U)
    assert abs(primary.Eprop-row.E)<1e-5
    G0=sol.isac.evaluate(primary.boundary[:-1,[0,1,2,6,7,8]],True)
    # Cross-check channel implementation using V35 analytic derivatives.
    g,h=grid(primary.fine,20,sol.links)
    for a,name in enumerate('cs'):
        ids=sol.links[2][:,a]>=0;req=sol.links[-1][ids,a]
        assert abs(g[ids,0,a]*req-getattr(G0,'gamma_'+name)[ids]).max()<1e-8
        assert abs(h[ids,0,a]*req[:,None]-getattr(G0,'grad_z_'+name)[ids]).max()<1e-7
    rr=replay(U,320);G=grid(rr.fine,320,sol.links)[0]
    assert valid(rr) and G.min()>=1-1e-6 and rr.Eprop+sol.svc<=70000
    assert abs(.9*(row.E+sol.svc)/7e4+.1*times.mean()/180-row.J)<1e-9
    out=dict(iteration=row['round'],completed_bits=done[-1].sum(),max_remaining_bits=(7e7-done[-1]).max(),
        peak_power_W=rf.max(),min_margin_db=10*np.log10(G.min()),terminal_pos_error_m=rr.stats['terminal_pos_error'])
    slots=pd.DataFrame(dict(slot=np.arange(1,181),comm=z['c'],target=z['kappa'],power_W=rf))
    for a,name in enumerate(['comm','sense']):
        ids=sol.links[2][:,a]>=0
        lin=G[ids,:,a]*sol.links[-1][ids,a,None]
        rates=1e7*np.log2(1+lin) if a==0 else 5e5*np.log2(1+120*lin)
        cap=np.trapezoid(rates,dx=1/320,axis=1)
        residual=cap-(O if a==0 else S).sum(1)[ids]
        out[name+'_slack_bits']=residual.min()
        out[name+'_slots']=ids.sum()
        slots.loc[ids,name+'_min_dB']=10*np.log10(lin.min(1))
        slots.loc[ids,name+'_slack_bits']=residual
        assert residual.min()>-1
    if save:
        dest=paths.final;dest.mkdir(exist_ok=True)
        df=pd.read_csv(seed);df[['u1','u2','u3','u4']]=U;df.to_csv(dest/'controls.csv',index=False)
        slots.to_csv(dest/'slots.csv',index=False)
        sol.plan.df.to_csv(dest/'plan.csv',index=False)
        z.update(raw_cost=row.J,E_prop_J=row.E,E_RF_J=row.RF,E_U_cmp_J=row.CPU,E_total_J=row.E+row.RF+row.CPU)
        np.savez(dest/'plan.npz',**z)
        pd.DataFrame(np.c_[np.arange(181),primary.boundary],columns='t x y z vx vy vz phi theta psi dphi dtheta dpsi E'.split()).to_csv(dest/'trajectory.csv',index=False)
        pd.DataFrame(dict(target=np.arange(1,6),completion_s=times,sensed=S.sum(0),local=L.sum(0),offload=O.sum(0),bs=B.sum(0),residual=7e7-done[-1])).to_csv(dest/'targets.csv',index=False)
        shutil.copyfile(paths.p2(row['round'])/'grids.csv',dest/'grids.csv')
        pd.DataFrame(dict(offset_s=np.arange(321)/320,comm_db=10*np.log10(G[:,:,0].min(0)),sense_db=10*np.log10(G[:,:,1].min(0)))).to_csv(dest/'margins.csv',index=False)
    return out
if __name__=='__main__':
    hist=pd.read_csv(paths.history)
    results=[verify(row,j==len(hist)-1) for j,row in hist.iterrows()]
    pd.DataFrame(results).to_csv(paths.analysis/'audit.csv',index=False)
    print(results[-1])
