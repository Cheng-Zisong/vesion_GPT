"""Audit all plotted incumbents against the same V35 flight, link and queue model."""
from verify import audit, OUT, ROOT, RUN, pd, json, np
from contextlib import redirect_stdout
import io
import sys
from pathlib import Path
from scipy.signal import find_peaks
from compare_runs import runs,names,load,read

def summarize(base,ix,result):
    q=load(base/'joint_P1_P2/incumbent_state.json')
    tab=[]
    for dt in [.05,.025,.0125,.00625,.003125]:
        s=result[str(dt)]
        tab.append(dict(case=names[ix],round=q['incumbent_round'],step=dt,pass_all=result['all_ok'],
                    plan_ok=result['plan_ok'],flight_links_ok=s['feasible'],
                    nominal_J=q['incumbent_joint_J'],replayed_J=s.get('J_recomputed'),
                    E_prop=s['E_prop_J'],terminal_cm=100*s.get('terminal_pos_error_m',np.nan),
                    terminal_v=s.get('terminal_speed_m_s'),alt_min=s.get('alt_min_m'),
                    max_sense_gap=s.get('max_sense_rel_violation'),max_comm_gap=s.get('max_comm_rel_violation'),
                    peak_above_10cm_m=max(s.get('peak_prominence_m',[]),default=0),
                    failure=[k for k,v in s.get('checks',{}).items() if not v]))
    return tab
def describe(which,out,inc,sub):
    track=read(inc/'p2_final_trajectory.csv')
    xy,z,v,w,E=track
    m=pd.read_csv(out/'sinr_replay.csv')
    q=pd.read_csv(inc/'p1_plan_best.csv')
    m['target']=q.kappa
    m['comm_margin']=m.gamma_c/m.gamma_c_req-1
    m['sense_margin']=m.gamma_s/m.gamma_s_req-1
    m['speed']=v[:-1]
    m['power']=w
    m['alt_m']=z[:-1]
    m['speed_change']=np.diff(v)
    m['power_change']=np.r_[0,np.diff(w)]
    m['heading_change']=np.r_[0,np.degrees(np.diff(np.unwrap(np.arctan2(*np.diff(xy,axis=0)[:,::-1].T))))]
    m.to_csv(out/'slot_metrics.csv',index=False)
    band=(v<3.6)&(np.arange(len(v))>10)&(np.arange(len(v))<170)
    windows=np.flatnonzero(np.diff(np.r_[False,band,False])).reshape(-1,2)
    print(names[which], 'v<3.6 windows',windows.tolist(), 'min margin times',int(m.comm_margin.idxmin()),int(m.sense_margin.idxmin()))
    for j1,j2 in windows:
        for j in [j1,j2]:
            seg=m.iloc[max(0,j-5):j+6]
            print('at',j,'targets',np.unique(seg.target),'min margins',seg.comm_margin.min(),seg.sense_margin.min())
    print('task seconds',sub['task_completion_s'],'one-bit slack',sub['time_with_1bit_slack_s'])
    return track
if __name__=='__main__':
    reports=[]
    for i,run in enumerate(runs):
        inc=run/'joint_P1_P2/incumbent'
        out=OUT/['historical_v33','historical_sparse','main','alternative'][i]
        out.mkdir(exist_ok=True)
        if i<2 and (out/'audit.json').is_file():
            res=load(out/'audit.json')
        else:
            with redirect_stdout(io.StringIO()):
                res=audit(inc,out)
        reports.extend(summarize(run,i,res))
        if i>=2:
            describe(i,out,inc,res)
    d=pd.DataFrame(reports)
    d.to_csv(OUT/'pair_audit.csv',index=False,encoding='utf-8-sig')
    print(d.groupby('case').agg({'pass_all':'all','terminal_cm':'max','max_sense_gap':'max','max_comm_gap':'max','alt_min':'min','peak_above_10cm_m':'max'}).to_string())
    for q in [0,1]:
        a=read(runs[2]/('P2/iter_00' if q==0 else 'joint_P1_P2/incumbent')/'p2_final_trajectory.csv')
        b=read(runs[3]/('P2/iter_00' if q==0 else 'joint_P1_P2/incumbent')/'p2_final_trajectory.csv')
        print('initial' if not q else 'final','rms diff xy,z,v,P',
              [round(float(np.sqrt(np.mean(np.sum((u-v)**2,axis=1) if u.ndim==2 else (u-v)**2))),4)
               for u,v in zip(a[:4],b[:4])])
