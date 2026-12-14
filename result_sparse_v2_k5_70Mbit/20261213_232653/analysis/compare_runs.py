"""Plots use saved joint incumbents only. Keep time and position in physical units."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.signal import find_peaks
OUT=Path(__file__).resolve().parent
MAIN=OUT.parent
ROOT=MAIN.parents[1]
sys.path.insert(0,str(ROOT))
from plot_p2_k5 import read,stats
V33=ROOT.parent/'V33/result_v32_newSolution_k5_70Mbit/20261208_152929'
BASE=ROOT/'result_sparse_k5_70Mbit/20261213_202544'
ALT=ROOT/'result_sparse_v2_alt_k5_70Mbit/20261213_233013'
runs=[V33,BASE,MAIN,ALT]
names=['V33','上一版稀疏 SQP','新版 · 原初值','新版 · 新路线']
palette=['#687891','#be612c','#007563','#6451aa','#97a4b4']
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#bdcad2',
                     'axes.labelcolor':'#52657a','xtick.color':'#52657a','ytick.color':'#52657a','text.color':'#172f44',
                     'axes.titlecolor':'#172f44','axes.titleweight':'bold','axes.titlelocation':'left',
                     'axes.grid':True,'grid.color':'#e3ebee','grid.linewidth':.7,
                     'axes.axisbelow':True,'lines.solid_capstyle':'round'})
def load(p):
    return json.loads(p.read_text(encoding='utf8'))
def measure(track):
    xy,z,v,w,E=track
    d=stats(track)
    phi=np.unwrap(np.arctan2(np.diff(xy[:,1]),np.diff(xy[:,0])))
    turn=np.degrees(abs(np.diff(phi)))
    idx=find_peaks(turn,distance=14,height=2)[0]+1
    idx=idx[(idx>10)&(idx<170)]
    d.update(turns_s=idx.tolist(),max_turn_deg=turn[10:-10].max(),
             major_dips_s=find_peaks(-v,prominence=.25)[0].tolist(),pmax_W=max(w),
             minimum_z=z.min(),vmax_m_s=max(v))
    return d

def read_run(path):
    joint=path/'joint_P1_P2'
    inc=joint/'incumbent'
    state=load(joint/'incumbent_state.json')
    plan=load(inc/'p1_plan_best.json')
    hist=pd.read_csv(joint/'joint_history.csv')
    track=read(inc/'p2_final_trajectory.csv')
    initial=read(path/'P2/iter_00/p2_final_trajectory.csv') if path in [MAIN,ALT] else None
    m=dict(outer=len(hist),best=int(state['incumbent_round']),J=state['incumbent_joint_J'],
           Tmean_s=np.mean(plan['completion_times_s']),total_J=plan['E_total_J'],**measure(track))
    if initial is not None:
        m.update(initial_E=initial[-1],initial_J=hist.iloc[0].incumbent_J_before,
                 initial_length_m=measure(initial)['xy_length_m'],initial_turns_s=measure(initial)['turns_s'])
    return track,initial,hist,m
def pair(axs,k,label,track,init=False):
    xy,z,v,w,E=track
    for ax,(x,y) in zip(axs.flat,[(xy[:,0],xy[:,1]),(np.arange(len(z)),z),
        (np.arange(len(v)),v),(np.arange(len(w))+.5,w)]):
        ax.plot(x,y,label=f'{label}   {E:,.0f} J',color=palette[k],ls='--' if init or k<2 else '-',
                lw=1.55 if init or k<2 else 2.1)

def chart(use,filename,heading,note):
    fig,axs=plt.subplots(2,2,figsize=(13,8.7))
    fig.subplots_adjust(left=.074,right=.97,bottom=.11,top=.82,hspace=.42,wspace=.22)
    fig.text(.059,.935,heading,weight='bold',fontsize=17)
    for k,label,track,init in use:
        pair(axs,k,label,track,init)
    for ax,ttl,unit in zip(axs.flat,['水平航迹','高度','水平速度','推进功率（每秒平均）'],['y  (m)','m','m/s','W']):
        ax.set_title(ttl,pad=9)
        ax.set_ylabel(unit)
        if ax!=axs[0,0]:
            ax.set(xlim=(0,180),xticks=np.arange(0,181,30),xlabel='时间  (s)')
    axs[0,0].set(xlim=(0,600),ylim=(0,600),xlabel='x  (m)')
    axs[0,0].set_aspect('equal',adjustable='box')
    axs[0,0].scatter(*np.asarray(sc['targets']).T[:2],marker='^',color='#566479',s=18,zorder=5)
    axs[0,0].scatter(*sc['bs'][:2],marker='s',color='#28354d',s=22,zorder=5)
    axs[0,1].axhline(60,color='#953445',ls=':',lw=1)
    axs[0,1].set_ylim(bottom=58.8)
    axs[1,0].set_ylim(bottom=0)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.053,.913),
               ncol=len(use),frameon=False,fontsize=9.6,columnspacing=1.6)
    fig.text(.059,.022,note+'  三角形为目标，方块为基站。曲线未滤波。',color='#52657a',fontsize=9.5)
    fig.savefig(OUT/filename,dpi=135)
    plt.close(fig)

def convergence():
    fig,axs=plt.subplots(2,2,figsize=(12.6,8.3))
    fig.subplots_adjust(left=.09,right=.97,bottom=.11,top=.82,hspace=.43,wspace=.25)
    fig.text(.06,.938,'联合优化与终点复核    /    K = 5，每目标 70 Mbit',weight='bold',fontsize=17)
    for k in range(4):
        hist=hists[k]
        rounds=np.r_[0,hist.outer_iter]
        j=np.r_[hist.incumbent_J_before.iloc[0],hist.incumbent_joint_J]
        for ax in axs[0]:
            ax.plot(rounds,j,color=palette[k],lw=1.9,label=names[k],marker='o',ms=3,ls='--' if k<2 else '-')
    axs[0,1].set_ylim(min(df.J)-.002,max(df.J)+.004)
    for i in [2,3]:
        r=detail[detail['case']==names[i]]
        for ax,col in zip(axs[1],['E_J','worst_pos_cm']):
            ax.plot(r['iteration'],r[col],color=palette[i],marker='o',ms=4,lw=1.9)
    axs[1,1].axhline(5,color='#953445',ls='--',lw=1.4)
    axs[1,1].set_ylim(bottom=0)
    for ax,title,y in zip(axs.flat,['历轮保留的联合目标 J','收敛区间放大','新版各轮 P2 输出的推进能耗','新版各轮 P2 在五种步长下的最大终点误差'],['J','J','焦耳','厘米']):
        ax.set(title=title,xlabel='外层轮次',ylabel=y)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=8,integer=True))
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.05,.916),ncol=4,frameon=False)
    fig.text(.06,.022,'上排为各轮验收后保留的最优解。下排含未通过外层验收的 P2 输出，红线为 5 厘米限值。',color='#52657a',fontsize=9.6)
    fig.savefig(OUT/'convergence.png',dpi=140)
    plt.close(fig)

if __name__=='__main__':
    sc=load(MAIN/'config/P2_effective.json')['scenario']
    tracks,inits,hists,metrics=map(list,zip(*(read_run(p) for p in runs)))
    df=pd.DataFrame(metrics,index=names)
    df.to_csv(OUT/'metrics.csv',encoding='utf-8-sig')
    print(df[['outer','best','J','Tmean_s','E_J','xy_length_m','heading_TV_deg','speed_step_std',
              'power_step_std','prominence_m','turns_s','major_dips_s']].round(6).to_string())
    rows=[]
    for i in [2,3]:
        for it in hists[i].itertuples():
            p=runs[i]/f'P2/iter_{it.outer_iter:02}'
            s=load(p/'p2_summary.json')
            a=list(s['grid_checks'].values())
            rows.append(dict(case=names[i],iteration=it.outer_iter,accepted=it.accepted,
                incumbent_J=it.incumbent_joint_J,p2_s=s['elapsed_s'],status=s['status'],
                attempts=len(s['corrections']),correction_steps=s['corrections'][-1]['iteration'],
                worst_pos_cm=max(z['terminal_pos_error_m'] for z in a)*100,
                min_margin=min(z['min_sinr_rel_margin'] for z in a),
                five_pass=len(a)==5 and all(z['feasible'] for z in a),
                **measure(read(p/'p2_final_trajectory.csv'))))
    detail=pd.DataFrame(rows)
    detail.to_csv(OUT/'rounds.csv',encoding='utf-8-sig',index=False)
    print(detail.groupby('case').agg({'p2_s':['mean','max'],'worst_pos_cm':'max','five_pass':'all','correction_steps':'sum'}))
    def final(i): return (i,names[i],tracks[i],False)
    chart([final(i) for i in range(4)],'comparison.png','联合实验保留方案    /    K = 5，每目标 70 Mbit',
          '各组独立优化调度和波束。虚线为历史方案，按本次五种步长复核均有超限。')
    chart([(2,'原初值',inits[2],True),final(2),(3,'新路线初值',inits[3],True),final(3)],
          'initialization.png','两种初始路线    /    优化前后对照','虚线为初始路线，实线为优化后保留的方案。')
    chart([final(i) for i in [0,2,3]],'two_seeds.png','新版稀疏 SQP 与 V33    /    K = 5，每目标 70 Mbit',
          '两次新版实验只更换初始控制量。V33 为历史结果，各组独立优化调度与波束。')
    convergence()
