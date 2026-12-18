"""Compare staged and adaptive vertical step metrics on a common grid."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from experiment import BASE, Experiment
from round_plots import plt, STYLE, GREEN, BLUE, GREY, MaxNLocator


def flight_metrics(rep, J=320):
    x=rep.fine
    z=x[:,2]
    section=z[70*J:100*J+1]
    end=(np.maximum.accumulate(section)-section).argmax()
    start=section[:end+1].argmax()
    window=z[80*J:90*J+1]
    decline=np.maximum.accumulate(window)-window
    low=decline.argmax()
    high=window[:low+1].argmax()
    peaks, props = find_peaks(z, prominence=1e-5)
    maximum=props['prominences'].max(initial=0.)
    return dict(drop_m=section[start]-section[end], start_s=70+start/J, end_s=70+end/J,
                drop_80_90_m=decline[low],high_s=80+high/J,low_s=80+low/J,
                high_m=window[high],low_m=window[low],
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
        if 'lambda_v' in r:
            cols.update(lambda_v=r.lambda_v,lambda_a=r.lambda_a)
        if 'weight_scale' in r:
            cols.update(eta_prev=r.eta_prev,weight_target=r.weight_target,weight_scale=r.weight_scale)
        cols.update(improvement=(history.J[i-1]-r.J)/history.J[i-1] if i else np.nan,
                    stale=r.stale)
        rows.append(cols)
        last=u
    return pd.DataFrame(rows),rep


def panel(title, subtitle, captions, ylabels):
    fig,grid=plt.subplots(2,2,figsize=(12,8.05))
    fig.subplots_adjust(left=.089,right=.965,bottom=.112,top=.822,hspace=.49,wspace=.25)
    fig.text(.055,.94,title,fontsize=18,weight='bold')
    fig.text(.055,.89,subtitle,color=GREY,fontsize=10)
    for ax,name,unit in zip(grid.flat,captions,ylabels):
        ax.set_title(name,loc='left',fontsize=12,pad=9,weight='bold')
        ax.set_ylabel(unit)
        ax.set_axisbelow(True)
        ax.grid(color='#dee8ef',lw=.72)
        ax.ticklabel_format(useOffset=False)
    return fig,grid.ravel()


def finish(fig,axes,dest,note):
    for ax in axes:
        ax.legend(loc='best',fontsize=9,frameon=True,facecolor='white',edgecolor='none')
    fig.text(.054,.022,note,color=GREY,fontsize=9)
    fig.savefig(dest,dpi=160)
    plt.close(fig)


def plot_comparison(dest,runs):
    fig,axes=panel('分阶段权重与自适应权重的收敛对比',
        '两版均从相同初始控制重新训练 P1。每个点对应本轮实际保留的联合方案，曲线止于各自的停止轮次。',
        ['联合目标','第 5 轮起的联合目标','总能耗','P2 实际采用的垂直速度增量权重'],
        ['J','J','总能耗 (kJ)','λv'])
    a,b,c,d=axes
    for ax in axes:
        ax.set_xlabel('交替轮次')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for name,col,style,r,rep in runs:
        last=r.iloc[-1]
        line=dict(color=col,lw=1.95,marker=style,ms=4.6)
        a.plot(r.iteration,r.objective,label=f'{name}   {last.objective:.6f}',**line)
        tail=r[r.iteration>=5]
        b.plot(tail.iteration,tail.objective,label=name,**line)
        c.plot(r.iteration,r.total_J/1000,label=f'{name}   {last.total_J/1000:.3f} kJ',**line)
        d.plot(r.iteration[1:],r.lambda_v[1:],label=name,**line)
    finish(fig,axes,dest/'convergence.png',
        '联合目标越低越好。总能耗包括推进、射频与机载计算能耗。两版均取 λa = 4λv，第 0 轮只初始化 P1。')
    fig,axes=panel('高度轨迹与局部回落',
        '按 3.125 ms 步长回放两版控制。左上和右上为最终方案，下方为每轮保留方案的高度变化。',
        ['全程高度','70–100 s 局部高度','80–90 s 最大回落','全程最大峰突出度'],
        ['高度 (m)','高度 (m)','回落 (cm)','峰突出度 (cm)'])
    a,b,c,d=axes
    for ax in (a,b):
        ax.set_xlabel('时间 (s)')
        ax.axvspan(80,90,color='#85b2bb',alpha=.15,lw=0)
    for ax in (c,d):
        ax.set_xlabel('交替轮次')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    a.set(xlim=(0,180),xticks=np.arange(0,181,30))
    b.set(xlim=(70,100))
    time=np.arange(180*320+1)/320
    tracks={'time_s':time}
    for idx,(name,col,style,r,rep) in enumerate(runs,4):
        last=r.iloc[-1]
        z=rep.fine[:,2]
        tracks[f'v{idx}_height_m']=z
        a.plot(time,z,color=col,lw=2,label=f'{name}   最低 {last.min_z_m:.3f} m')
        loc=(time>=70)&(time<=100)
        b.plot(time[loc],z[loc],color=col,lw=2,label=f'{name}   回落 {100*last.drop_80_90_m:.2f} cm')
        b.scatter([last.high_s,last.low_s],[last.high_m,last.low_m],color=col,s=23,marker=style,zorder=4)
        tail=r[r.iteration>=4]
        for ax,metric in [(c,'drop_80_90_m'),(d,'max_peak_m')]:
            ax.plot(tail.iteration,tail[metric]*100,color=col,marker=style,ms=4.5,lw=1.9,
                    label=f'{name}   {last[metric]*100:.2f} cm')
    finish(fig,axes,dest/'height_comparison.png',
        '回落取阴影区间内先高后低的最大高度差。下方从第 4 轮开始展示，以便辨认后期变化。图例给出末轮数值。')
    pd.DataFrame(tracks).to_csv(dest/'heights.csv',index=False)


@plt.rc_context(STYLE)
def compare(new,old):
    assert np.array_equal(np.load(new.p2(0)/'U.npy'),np.load(old.p2(0)/'U.npy'))
    assert (new.config/'P1_effective.yaml').read_bytes()==(old.config/'P1_effective.yaml').read_bytes()
    assert (old.p1(0)/'checked/p1_plan_best.csv').read_bytes()==(new.p1(0)/'checked/p1_plan_best.csv').read_bytes()
    configs=[]
    for run,key in [(old,'vertical_step_schedule'),(new,'vertical_step_adaptive')]:
        cfg=json.loads((run.config/'P2_effective.json').read_text('utf8'))
        cfg['p2'].pop(key)
        configs.append(cfg)
    assert configs[0]==configs[1]
    dest=new.analysis
    runs=[]
    summary=[]
    for name,run,color,marker in [('V4 分阶段',old,BLUE,'o'),('V5 自适应',new,GREEN,'D')]:
        rounds,rr=evaluate(run)
        rounds.to_csv(dest/('rounds.csv' if run==new else 'rounds_v4.csv'),index=False)
        last=rounds.iloc[-1]
        summary.append(dict(version=name,**last.to_dict()))
        runs.append((name,color,marker,rounds,rr))
    plot_comparison(dest,runs)
    df=pd.DataFrame(summary)
    # Retrospective common level, independent of different stopping rounds.
    best=df.objective.min()
    start=runs[0][3].objective.iloc[0]
    level=start-.99*(start-best)
    df['common_99pct_J']=level
    df['first_round_99pct']=[r.loc[r.objective<=level,'iteration'].min()
                             for _,_,_,r,_ in runs]
    df['first_round_within_0p1pct']=[r.loc[r.objective<=1.001*best,'iteration'].min()
                                     for _,_,_,r,_ in runs]
    df.to_csv(dest/'comparison.csv',index=False,encoding='utf-8-sig')
    cols=['iteration','choice','lambda_v','lambda_a','objective','improvement',
          'total_J','prop_J','RF_J','CPU_J','completion_s','drop_80_90_m','drop_m','max_peak_m']
    left,right=(entry[3][cols] for entry in runs)
    paired=left.merge(right,on='iteration',how='outer',suffixes=('_v4','_v5'),sort=True)
    for key in ['objective','total_J','prop_J','completion_s','drop_80_90_m','max_peak_m']:
        paired[key+'_delta']=paired[key+'_v5']-paired[key+'_v4']
    paired.to_csv(dest/'per_iteration.csv',index=False)
    print(df.T.to_string())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--v4',type=Path,default=BASE.parent/'V35_GPT_continuous_4/result_continuous_k5_70Mbit/20261217_151747')
    args=parser.parse_args()
    os.environ['CT_RUN_DIR']=str(args.run.resolve())
    compare(Experiment(args.run.resolve()),Experiment(args.v4.resolve()))
