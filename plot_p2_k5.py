"""Unfiltered boundary states, interval-average electrical propulsion power."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from check_p2_k5 import OUT, ROOT, RUN

def read(f):
    d = pd.read_csv(f)
    xy = d[['x_m','y_m']].to_numpy()
    v = np.hypot(d.vx_m_s,d.vy_m_s).to_numpy()
    w = np.diff(d.Eprop_J)/np.diff(d.time_s)
    return xy,d.z_m.to_numpy(),v,w,d.Eprop_J.iloc[-1]

def stats(a):
    xy,z,v,w,e = a
    pk,props = find_peaks(z,prominence=.1)
    heading = np.unwrap(np.arctan2(*np.diff(xy,axis=0)[:,::-1].T))
    return dict(E_J=e,altitude_TV_m=abs(np.diff(z)).sum(),
                peaks_s=pk.tolist(),prominence_m=props['prominences'].round(3).tolist(),
                speed_step_std=np.std(np.diff(v[10:-10])),power_step_std=np.std(np.diff(w[10:-10])),
                xy_length_m=np.linalg.norm(np.diff(xy,axis=0),axis=1).sum(),
                heading_TV_deg=np.degrees(abs(np.diff(heading[10:-10])).sum()))

def plot(case, series):
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,
                         'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes = plt.subplots(2,2,figsize=(12,8.3))
    plt.subplots_adjust(left=.08,right=.97,bottom=.09,top=.83,hspace=.39,wspace=.23)
    title = '后期保存解' if case=='late' else '首轮计划'
    fig.text(.06,.94,'K = 5   /   70 Mbit     '+title+'下的 P2 对照',fontsize=18,weight='bold',color='#132f46')
    for label,key,color,ls in series:
        xy,z,v,w,e = runs[key]
        for ax,(x,y) in zip(axes.flat,[(xy[:,0],xy[:,1]),(np.arange(len(z)),z),
                                        (np.arange(len(v)),v),(np.arange(len(w))+.5,w)]):
            ax.plot(x,y,color=color,label=f'{label}   {e:,.1f} J',lw=2 if key.endswith('sparse') else 1.45,ls=ls)
    axes[0,0].set_aspect('equal',adjustable='datalim')
    for ax,caption,xl,yl in zip(axes.flat,['水平航迹','飞行高度','水平速度','每秒平均推进电功率'],
                                ['x  (m)','时间  (s)','时间  (s)','时间  (s)'],['y  (m)','m','m/s','W']):
        ax.grid(color='#e4ebf0',lw=.7)
        ax.set_title(caption,loc='left',weight='bold',color='#132f46')
        ax.set(xlabel=xl,ylabel=yl)
        if xl!='x  (m)':
            ax.set(xlim=(0,180),xticks=np.arange(0,181,30))
        ax.spines[['left','bottom']].set_color('#acbbc5')
    axes[0,1].axhline(60,c='#b94a46',ls=':',lw=1)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.053,.926),ncol=3,frameon=False)
    note = 'V33 为独立联合实验，计划和波束不同，仅供形状参考。' if case=='late' else '初始控制需先修复终点，虚线显示修复前输入。'
    fig.text(.065,.019,note+'两种 V35 求解器使用相同的固定计划与波束。曲线未做滤波。',color='#435466',fontsize=9)
    fig.savefig(OUT/(case+'.png'),dpi=165)
    plt.close(fig)

if __name__=='__main__':
    runs = {f.parent.name:read(f) for f in sorted(OUT.glob('*/p2_final_trajectory.csv'))
            if f.parent.name.endswith(('_tr','_sparse'))}
    runs['V33'] = read(ROOT.parent/'V33/result_v32_newSolution_k5_70Mbit/20261208_152929/joint_P1_P2/incumbent/p2_final_trajectory.csv')
    runs['seed'] = read(RUN/'initial_trajectory/initial_p2_true_bemt_replay.csv')
    runs['late'] = read(RUN/'joint_P1_P2/incumbent/p2_final_trajectory.csv')
    runs['perturbed'] = read(OUT/'perturbed_sparse/perturbed_trajectory.csv')
    metrics = pd.DataFrame({key:stats(a) for key,a in runs.items()}).T
    metrics.to_csv(OUT/'metrics.csv')
    print(metrics.to_string())
    for case,ref in [('late',('V33 参考','V33')),('seed',('原始输入','seed'))]:
        plot(case, [(*ref,'#8297a6','--'),('原信赖域 SQP',case+'_tr','#cf643d','-'),
                    ('稀疏 SQP',case+'_sparse','#007872','-')])
    diffs = {}
    for suffix in ('','_tr','_sparse'):
        a,b = runs['late'+suffix],runs['perturbed'+suffix]
        diffs[suffix or 'input'] = dict(speed_rmse_first_15=float(np.sqrt(np.mean((a[2][:16]-b[2][:16])**2))),
                                         power_rmse_first_15=float(np.sqrt(np.mean((a[3][:15]-b[3][:15])**2))))
    (OUT/'sensitivity.json').write_text(json.dumps(diffs,indent=2))
    print(diffs)
