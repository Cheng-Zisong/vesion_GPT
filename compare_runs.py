"""Compare one V2 run to the two historical original-route runs without modifying them."""
import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from experiment import BASE, Experiment
from round_plots import plt, STYLE, BLUE, GREEN, ORANGE, GREY, MaxNLocator


def metrics(x):
    z = x[:, 2]
    peaks, props = find_peaks(z, prominence=.1)
    return dict(xy_length_m=np.linalg.norm(np.diff(x[:,:2],axis=0),axis=1).sum(),
                altitude_TV_m=np.abs(np.diff(z)).sum(), peaks_gt_10cm=len(peaks),
                height_min_m=z.min(), mean_height_m=z.mean(),
                peak_prominence_m=props['prominences'].max(initial=0),
                speed_max_mps=np.linalg.norm(x[:,3:6],axis=1).max(),
                power_max_W=np.diff(x[:,12]).max())


def rounds(exp, h):
    from beams import replay
    rows = []
    last = None
    for i, rec in h.iterrows():
        d = exp.p2(i)
        U = np.load(d/'U.npy')
        x = replay(U).boundary
        g = pd.read_csv(d/'grids.csv')
        item = dict(iteration=i, choice=rec.choice, changed=last is not None and not np.array_equal(last,U),
                    J=rec.J, E_J=rec.E, RF_J=rec.RF, CPU_J=rec.CPU, time_s=rec['T'],
                    worst_pos_cm=100*g.err.max(), min_c_db=g.c_db.min(), min_s_db=g.s_db.min(),
                    **metrics(x))
        if i:
            corr = pd.read_csv(d/'corrections.csv')
            item.update(sqp_best_Joules=pd.read_csv(d/'sqp.csv').E.min(),
                        candidate_Joules=corr.E.iloc[-5], selected_rank=int(corr['rank'].iloc[-1]),
                        correction_steps=int(corr.correction.iloc[-1]), attempts=len(corr[['rank','correction']].drop_duplicates()))
        rows.append(item)
        last = U
    pd.DataFrame(rows).to_csv(exp.analysis/'rounds.csv', index=False)


@plt.rc_context(STYLE)
def compare(exp, v1, old):
    from solver import Whole, grid, replay, controls
    h = pd.read_csv(exp.history)
    rounds(exp,h)
    before = pd.read_csv(v1.history)
    start = np.load(exp.p2(0)/'U.npy')
    assert np.array_equal(start, np.load(v1.p2(0)/'U.npy'))
    assert np.array_equal(start, controls(old.p2(0)/'p2_final_controls.csv'))
    old_h = pd.read_csv(old.history)
    old_x = replay(controls(old.final/'p2_final_controls.csv'))
    old_g = grid(old_x.fine,20,Whole(old.final).links)[0]
    bad = (old_g.min(axis=1) < 1-1e-6).sum(axis=0)
    assert abs(old_x.Eprop-old_h.iloc[-1].E_prop_J)<1e-5
    fig, axes = plt.subplots(2,2,figsize=(12,8.6))
    fig.subplots_adjust(left=.085, right=.97, top=.82, bottom=.103, wspace=.24, hspace=.42)
    fig.text(.058,.938,'相同初始控制下的三组联合优化',fontsize=19,weight='bold')
    fig.text(.058,.892,f'五目标，每目标 70 Mbit，任务时长 180 s。旧版仅约束时隙初，按 50 ms 网格回放有 {bad[0]} 个通信时隙和 {bad[1]} 个感知时隙违约。',color=GREY)
    a,b,c,d = axes.flat
    for ax,title in zip(axes.flat,['水平轨迹','飞行高度','推进能耗','联合目标']):
        ax.set_title(title,loc='left',pad=10,weight='bold',fontsize=12)
        ax.grid(color='#e2eaf0',lw=.75)
        ax.set_axisbelow(True)
    cases = [
        ('旧版（时隙初）', GREY, '--', old_x.boundary, old_h.outer_iter, old_h.E_prop_J, old_h.incumbent_joint_J,
         old_h.avg_completion_time_s, old_h.E_total_J),
        *[(name,col,'-',replay(np.load(run.p2(len(df)-1)/'U.npy')).boundary, df['round'], df.E, df.J, df['T'], df.E+df.CPU+df.RF)
          for name,col,run,df in [('连续版',ORANGE,v1,before),('连续版 2',GREEN,exp,h)]]]
    summary = []
    for label,color,ls,x,idx,e,j,t,etotal in cases:
        style = dict(color=color,label=label,ls=ls,lw=2.0)
        a.plot(x[:,0],x[:,1], **style)
        b.plot(x[:,2],**style)
        c.plot(idx,e/1000,marker='o',ms=3.6,**style)
        d.plot(idx,j,marker='o',ms=3.6,**style)
        summary.append(dict(case=label, rounds=idx.iloc[-1], J=j.iloc[-1], E_prop_J=e.iloc[-1],
                            total_J=etotal.iloc[-1], T_s=t.iloc[-1], **metrics(x)))
    a.set(xlabel='x (m)', ylabel='y (m)', aspect='equal', anchor='W')
    zoom = fig.add_axes([.349, .58, .12, .18])
    zoom.set_title('局部高度 (m)', fontsize=10, pad=7)
    for _, color, ls, x, *_ in cases:
        zoom.plot(np.arange(70,101), x[70:101,2], ls, color=color, lw=1.65)
    zoom.set(xlim=(70,100),xticks=[70,80,90,100],xlabel='时间 (s)')
    zoom.tick_params(labelsize=8)
    zoom.grid(color='#e2eaf0',lw=.7)
    a.legend(frameon=False,fontsize=9,loc='upper left')
    b.set(xlabel='时间 (s)',ylabel='高度 (m)',xlim=(0,180))
    b.set_xticks(range(0,181,30))
    c.set(xlabel='交替轮次',ylabel='能耗 (kJ)')
    d.set(xlabel='交替轮次',ylabel='联合目标 J')
    for ax in (c,d):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    d.legend(frameon=False,fontsize=9)
    fig.text(.06,.018,'各曲线按实际轮数绘制。水平航程与高度变化按 1 s 边界状态计算，旧版曲线从第 1 轮开始。',color=GREY,fontsize=9)
    fig.savefig(exp.analysis/'comparison.png',dpi=180)
    plt.close(fig)
    data=pd.DataFrame(summary)
    data.to_csv(exp.analysis/'comparison.csv',index=False,encoding='utf-8-sig')
    print(data.to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--v1',type=Path,default=BASE.parent/'V35_GPT_continuous/result_continuous_k5_70Mbit/20261216_104157')
    parser.add_argument('--old',type=Path,default=BASE.parent/'V35_GPT/result_sparse_v2_k5_70Mbit/20261213_232653')
    args=parser.parse_args()
    os.environ['CT_RUN_DIR']=str(args.run.resolve())
    compare(Experiment(args.run.resolve()),Experiment(args.v1.resolve()),Experiment(args.old.resolve()))
