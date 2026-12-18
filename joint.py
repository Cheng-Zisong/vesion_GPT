from solver import *
import shutil
def prepare(d,U):
    # Enforce a small numerical guard on selected beams using all replay grids.
    old=Whole(d)
    z=dict(np.load(d/'p1_plan_best.npz',allow_pickle=False))
    df=old.plan.df.copy()
    out=d/'checked';out.mkdir(exist_ok=True)
    replays=[replay(U,J) for J in [20,40,80,160,320]]
    lo=np.minimum.reduce([grid(r.fine,J,old.links)[0].min((1,2)) for J,r in zip([20,40,80,160,320],replays)])
    for n in np.flatnonzero(lo<1.002):
        a=int(df.c[n]);k=int(df.kappa[n])
        geom=np.concatenate([r.fine[n*J:(n+1)*J+1][:,[0,1,2,6,7,8]] for J,r in zip([20,40,80,160,320],replays)])
        geom[[len(geom)//2,10]]=geom[[10,len(geom)//2]]
        hs=[];th=[]
        if a:hs.append([old.isac._comm_channel(x,False)[0] for x in geom]);th.append(old.isac.gamma_c_base)
        if k:hs.append([old.isac._sense_channel(x,k-1,False)[0] for x in geom]);th.append(old.isac.gamma_s_base)
        for guard in [1.003,1.0001,1.]:
            sol=solve(np.asarray(hs),np.array(th)*guard)
            if sol is not None:break
        if sol is None:
            if lo[n]<1-1e-6:return None
            continue
        W,p=sol
        if a:z['w_c'][n]=W[0]
        if k:z['w_s'][n]=W[-1]
        z['tx_power_w'][n]=df.loc[n,'P_tx_W']=p
    df.to_csv(out/'p1_plan_best.csv',index=False)
    np.savez(out/'p1_plan_best.npz',**z)
    return out
def assess(plan,U):
    if plan is None:return
    sol=Whole(plan)
    rows=[]
    for J in [20,40,80,160,320]:
        r=replay(U,J)
        G=grid(r.fine,J,sol.links)[0]
        if not valid(r) or G.min()<1-1e-6 or sol.plan.p_rf_w.max()>1+1e-8 or r.Eprop+sol.svc>70000:return
        rows.append(dict(dt=1/J,E=r.Eprop,err=r.stats['terminal_pos_error'],speed=r.stats['terminal_speed'],height=r.stats['alt_min'],
            c_db=10*np.log10(G[:,:,0].min()),s_db=10*np.log10(G[:,:,1].min())))
    z=dict(np.load(plan/'p1_plan_best.npz'))
    t=z['completion_times_s'].mean()
    E=rows[0]['E']
    return dict(J=.9*(E+sol.svc)/70000+.1*t/180,E=E,T=t,RF=sol.plan.E_RF_J,CPU=sol.plan.Ecpu,plan=plan.relative_to(paths.root).as_posix(),audit=rows)

def export_p2(d, controls_used):
    """Export the P2 candidate before the joint acceptance decision."""
    frame = pd.read_csv(seed)
    frame[['u1','u2','u3','u4']] = controls_used
    frame.to_csv(d/'p2_final_controls.csv', index=False)
    states = replay(controls_used).boundary
    pd.DataFrame(np.c_[np.arange(len(states)),states],
                 columns='t x y z vx vy vz phi theta psi dphi dtheta dpsi E'.split()
                 ).to_csv(d/'p2_final_trajectory.csv', index=False)

def main():
    history=paths.history
    records=pd.read_csv(history,float_precision='round_trip').to_dict('records') if history.exists() else []
    if records:
        last=records[-1];U=np.load(paths.p2(last['round'])/'U.npy')
        plan=paths.root/last['plan'];best=assess(plan,U);stale=last['stale']
    else:
        U=controls();plan=prepare(paths.p1(0),U);best=assess(plan,U);stale=0
        assert best,'initial plan failed'
    for i in range(len(records),26):
        if stale>=5:break
        d1,d2=paths.p1(i),paths.p2(i)
        d2.mkdir(exist_ok=True)
        weights=vertical_weights(cfg,records)
        prev=best['J'];src='initial';fixed=fresh=None
        if i:
            trial=d2/'trial.npy'
            if not trial.exists():
                V=Whole(plan,step_weights=weights).optimize(U,d2);np.save(trial,V)
            V=np.load(trial)
            export_p2(d2,V)
            fixed=assess(plan,V)
            if not (d1/'p1b_training_summary.json').exists():
                p1(V,d1,2.5*max(0,1-max(0,i-18)/12),plan.parent/'checkpoints/ppo_final.pt',i)
            if (d1/'p1_plan_best.csv').exists():
                fresh=assess(prepare(d1,V),V)
            src='keep'
            for name,v in [('carry',fixed),('ppo',fresh)]:
                if v and v['J']<best['J']-1e-12:
                    best=v;plan=paths.root/v['plan'];U=V;src=name
            stale=stale+1 if (prev-best['J'])/prev<.0001 else 0
        else:
            export_p2(d2,U)
        np.save(d2/'U.npy',U)
        pd.DataFrame(best['audit']).to_csv(d2/'grids.csv',index=False)
        records.append(dict(round=i,stale=stale,choice=src,fixed=fixed and fixed['J'],fresh=fresh and fresh['J'],
              **weights,**{k:v for k,v in best.items() if k!='audit'}))
        temporary=history.with_suffix('.tmp')
        pd.DataFrame(records).to_csv(temporary,index=False)
        temporary.replace(history)
        print('AO',records[-1],flush=True)
        from round_plots import render_round
        render_round(paths, pd.DataFrame(records), i)
if __name__=='__main__':main()
