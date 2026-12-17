"""Compare two full runs with the same initial controls and evaluation grid."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from experiment import BASE, Experiment
from round_plots import plt, STYLE, GREEN, ORANGE, GREY, MaxNLocator


def flight_metrics(rep, J=320):
    x=rep.fine
    z=x[:,2]
    section=z[70*J:100*J+1]
    end=(np.maximum.accumulate(section)-section).argmax()
    start=section[:end+1].argmax()
    peaks, props = find_peaks(z, prominence=1e-5)
    maximum=props['prominences'].max(initial=0.)
    return dict(drop_m=section[start]-section[end], start_s=70+start/J, end_s=70+end/J,
                max_peak_m=maximum, n_peaks_10cm=(props['prominences']>=.1).sum(),
                peak_s=peaks[props['prominences'].argmax()]/J if len(peaks) else np.nan,
                total_variation_m=np.abs(np.diff(z)).sum(), min_z_m=z.min(),
                max_z_m=z.max(), avg_z_m=z.mean(),
                xy_length_m=np.linalg.norm(np.diff(rep.boundary[:,:2],axis=0),axis=1).sum(),
                max_speed=np.linalg.norm(x[:,3:6],axis=1).max(), peak_W=np.diff(x[:,12]).max()*J)


def evaluate(run):
    from beams import replay
    history=pd.read_csv(run.history)
    rows=[]
    last=None
    for i,r in history.iterrows():
        folder=run.p2(i)
        u=np.load(folder/'U.npy')
        changed=last is not None and not np.array_equal(u,last)
        if i==0 or changed:
            rep=replay(u,320)
            metrics=flight_metrics(rep)
        summary=json.loads((run.p1(i)/'p1b_training_summary.json').read_text('utf8'))
        assert summary['updates_completed']==(100 if i else 200) and summary['seed']==2026+i
        assert summary['episodes_per_update']==32
        g=pd.read_csv(folder/'grids.csv')
        assert abs(rep.Eprop-g.E.iloc[-1])<1e-5
        cols=dict(iteration=i,choice=r.choice,plan=r.plan,changed=changed,
                  objective=r.J,prop_J=r.E,total_J=r.E+r.RF+r.CPU,RF_J=r.RF,CPU_J=r.CPU,
                  completion_s=r['T'],max_pos_cm=100*g.err.max(),min_comm_dB=g.c_db.min(),
                  min_sense_dB=g.s_db.min(),**metrics)
        if i:
            a=pd.read_csv(folder/'corrections.csv')
            cols.update(corrections=a.correction.iloc[-1],rank=a['rank'].iloc[-1],
                        before_audit_J=pd.read_csv(folder/'sqp.csv').E.min())
        rows.append(cols)
        last=u
    return pd.DataFrame(rows),rep


@plt.rc_context(STYLE)
def compare(new,old):
    assert np.array_equal(np.load(new.p2(0)/'U.npy'),np.load(old.p2(0)/'U.npy'))
    assert (new.config/'P1_effective.yaml').read_bytes()==(old.config/'P1_effective.yaml').read_bytes()
    cfg=json.loads((new.config/'P2_effective.json').read_text('utf8'))
    w=cfg['p2'].pop('vertical_step_metric')
    assert cfg==json.loads((old.config/'P2_effective.json').read_text('utf8'))
    assert (old.p1(0)/'checked/p1_plan_best.csv').read_bytes()==(new.p1(0)/'checked/p1_plan_best.csv').read_bytes()
    dest=new.analysis
    fig,axes=plt.subplots(2,2,figsize=(12,8.2))
    fig.subplots_adjust(left=.082,right=.967,top=.822,bottom=.115,wspace=.23,hspace=.46)
    fig.text(.055,.94,'垂直速度增量对联合优化的影响',fontsize=18,weight='bold')
    fig.text(.055,.893,f'同一初始控制与随机种子，两组均从第 0 轮训练 P1。新增权重为 {w["lambda_v"]:g} 和 {w["lambda_a"]:g}，其余配置相同。',color=GREY)
    a,b,c,d=axes.flat
    for ax,title in zip(axes.flat,['局部高度与回落','全程高度','水平飞行轨迹','保留方案的联合目标']):
        ax.set_title(title,loc='left',fontsize=12,weight='bold',pad=10)
        ax.grid(color='#dee8ef',lw=.72)
        ax.set_axisbelow(True)
    a.axvspan(80,90,color='#85b2bb',alpha=.13,lw=0)
    b.axvspan(70,100,color='#85b2bb',alpha=.13,lw=0)
    zoom=b.inset_axes([.23,.43,.50,.42])
    zoom.set_title('53 s 附近高度 (m)',fontsize=9,pad=4)
    zoom.set_xlim(45,65)
    zoom.tick_params(labelsize=8)
    zoom.grid(color='#dee8ef',lw=.6)
    summary=[]
    t=np.arange(180*320+1)/320
    tracks={'time_s':t}
    for name,run,col in [('连续版 2',old,ORANGE),('连续版 3',new,GREEN)]:
        rounds,rr=evaluate(run)
        rounds.to_csv(dest/('rounds.csv' if run==new else 'rounds_v2.csv'),index=False)
        last=rounds.iloc[-1]
        summary.append(dict(version=name,**last.to_dict()))
        label=f'{name}   {last.drop_m:.3f} m'
        x=rr.fine
        tracks['v3_height_m' if run==new else 'v2_height_m']=x[:,2]
        window=(t>=70)&(t<=100)
        a.plot(t[window],x[window,2],color=col,lw=2.1,label=label)
        if last.drop_m>1.e-4:
            ii=np.rint([last.start_s*320,last.end_s*320]).astype(int)
            a.scatter(t[ii],x[ii,2],color=col,s=25,zorder=4)
        b.plot(t,x[:,2],color=col,lw=1.9,label=name)
        local=(t>=45)&(t<=65)
        zoom.plot(t[local],x[local,2],color=col,lw=1.6)
        if run==new:
            j=int(round(last.peak_s*320))
            zoom.scatter(t[j],x[j,2],color=col,s=17,zorder=4)
        c.plot(x[:,0],x[:,1],color=col,lw=2,label=f'{name}   {last.xy_length_m:.1f} m')
        d.plot(rounds.iteration,rounds.objective,color=col,marker='o',ms=4,lw=1.8,label=f'{name}   {last.objective:.6f}')
    a.set(xlim=(70,100),xlabel='时间 (s)',ylabel='高度 (m)')
    b.set(xlim=(0,180),xticks=np.arange(0,181,30),xlabel='时间 (s)',ylabel='高度 (m)')
    c.set(aspect='equal',xlabel='x (m)',ylabel='y (m)')
    d.set(xlabel='交替轮次',ylabel='联合目标 J')
    d.xaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in (a,c,d):
        ax.legend(loc='best',fontsize=9,frameon=True,facecolor='white',edgecolor='none')
    fig.text(.053,.02,'高度用 3.125 ms 步长回放，回落取 70–100 s 内从高点到随后低点的最大高度差。曲线止于各自实际停止轮次。',color=GREY,fontsize=9)
    fig.savefig(dest/'comparison.png',dpi=165)
    plt.close(fig)
    pd.DataFrame(tracks).to_csv(dest/'heights.csv',index=False)
    df=pd.DataFrame(summary)
    df.to_csv(dest/'comparison.csv',index=False,encoding='utf-8-sig')
    print(df.T.to_string())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--v2',type=Path,default=BASE.parent/'V35_GPT_continuous_2/result_continuous_k5_70Mbit/20261217_094926')
    args=parser.parse_args()
    os.environ['CT_RUN_DIR']=str(args.run.resolve())
    compare(Experiment(args.run.resolve()),Experiment(args.v2.resolve()))
