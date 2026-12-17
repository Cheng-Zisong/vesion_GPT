from beams import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
mpl.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
   'axes.unicode_minus':False,'xtick.color':'#4B576B','ytick.color':'#4B576B','axes.edgecolor':'#8997A3','axes.labelcolor':'#283B51','text.color':'#152F48'})
blue='#13689B';green='#038475';orange='#BE591B';gray='#778496'
d=paths.final;h=pd.read_csv(paths.history);t=pd.read_csv(d/'trajectory.csv')
b=pd.read_csv(paths.p1(0)/'input_trajectory.csv');v=pd.read_csv(d/'margins.csv')
fig,axs=plt.subplots(2,2,figsize=(11.4,8.1))
fig.subplots_adjust(left=.085,right=.916,wspace=.28,hspace=.53,top=.86,bottom=.095)
fig.text(.06,.944,'五目标通感算联合优化',fontsize=19,weight='bold')
fig.text(.06,.904,'每目标 70 Mbit   /   任务周期 180 s   /   调度时隙与控制段均为 1 s   /   随机种子 2026',fontsize=10,color=gray)
for ax in axs.flat:
    ax.grid(axis='y',alpha=.23);ax.set_axisbelow(True)
a=axs[0,0];a.set_title('A   联合目标随交替轮次变化',loc='left',pad=9)
a.plot(h['round'],h.J,'o-',color=blue,ms=4,lw=2)
a.set_xlabel('交替轮次');a.set_ylabel('联合目标 J');a.xaxis.set_major_locator(MaxNLocator(integer=True))
a.text(.97,.9,f'{h.J.iloc[0]:.5f}  →  {h.J.iloc[-1]:.5f}',transform=a.transAxes,ha='right',color=blue)
a=axs[0,1];a.set_title('B   推进能耗与平均任务完成时间',loc='left',pad=9)
a.plot(h['round'],h.E/1000,'o-',color=green,ms=4);a.set_ylabel('推进能耗 (kJ)',color=green)
a.set_xlabel('交替轮次');a.xaxis.set_major_locator(MaxNLocator(integer=True))
r=a.twinx();r.plot(h['round'],h['T'],'s--',color=orange,ms=4);r.set_ylabel('平均完成时间 (s)',color=orange)
a=axs[1,0];a.set_title('C   水平轨迹与目标位置',loc='left',pad=9)
a.plot(b.x_m,b.y_m,'--',color=gray,label='初始轨迹');a.plot(t.x,t.y,color=blue,label='最终轨迹',lw=2)
for i,(x,y,_) in enumerate(cfg['scenario']['targets']):
    a.scatter(x,y,color=orange,zorder=4);a.annotate(f'目标 {i+1}',(x,y),xytext=(5,4),textcoords='offset points',fontsize=8)
a.scatter(300,400,marker='^',color=green,s=52);a.text(316,399,'基站',fontsize=8)
a.set(xlim=(0,660),ylim=(0,600),xlabel='x (m)',ylabel='y (m)');a.set_aspect('equal',adjustable='box',anchor='W')
a.legend(frameon=False,bbox_to_anchor=(1.02,.86),loc='upper left')
a=axs[1,1];a.set_title('D   各时隙内相同偏移处的最小 SINR 裕度',loc='left',pad=9)
a.plot(v.offset_s,v.comm_db,color=blue,label='通信');a.plot(v.offset_s,v.sense_db,color=orange,label='感知')
a.axhline(0,lw=.8,color='black',ls=':');a.set_xlim(0,1);a.set_xlabel('距时隙起点的时间 (s)');a.set_ylabel('最小裕度 (dB)')
a.legend(frameon=False,loc='best')
fig.text(.56,.017,'步长 3.125 ms，右端点沿用本时隙波束。',fontsize=9,color=gray)
for ext in ['png','pdf']:fig.savefig(paths.analysis/('results.'+ext),dpi=190,bbox_inches='tight',pad_inches=.18)
