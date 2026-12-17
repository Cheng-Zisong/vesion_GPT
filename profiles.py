from beams import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
mpl.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,'axes.edgecolor':'#b0becb','text.color':'#142f46','ytick.color':'#465869','xtick.color':'#465869','axes.labelcolor':'#304659','pdf.fonttype':42})
d=paths.final
out=paths.analysis/'profiles'
out.mkdir(exist_ok=True)
J=320
t=np.arange(180*J+1)/J
profiles=[]
history=pd.read_csv(paths.history)
last=int(history['round'].iloc[-1])
best=int(history.loc[history.J.idxmin(),'round'])
for i in [0,last]:
    u=np.load(paths.p2(i)/'U.npy')
    if i:assert np.allclose(u,controls(d/'controls.csv'),rtol=1e-12)
    x=replay(u,J).fine
    power=np.diff(x[:,12])*J
    speed=np.linalg.norm(x[:,3:6],axis=1)
    h=x[:,2]
    rf=pd.read_csv(d/'slots.csv').power_W.to_numpy() if i else pd.read_csv(paths.p1(0)/'checked/p1_plan_best.csv').P_tx_W.to_numpy()
    print(i,'E, mean, range, peak time',x[-1,12],power.mean(),power.min(),power.max(),power.argmax()/J,'vmax, t',speed.max(),speed.argmax()/J,'height min,t,max',h.min(),h.argmin()/J,h.max(),'RF',rf.sum(),rf.max())
    profiles.append([power,speed,h,rf])
df=pd.DataFrame(dict(time_s=t))
for name,(p,v,h,r) in zip(['initial','final'],profiles):
    df[name+'_prop_W_next_step']=np.r_[p,np.nan];df[name+'_speed_m_s']=v;df[name+'_height_m']=h
    df[name+'_rf_W']=np.r_[r.repeat(J),np.nan]
df.to_csv(out/'profiles.csv',index=False,float_format='%.10g')
def setup(ax):
    ax.set_xlim(0,180);ax.set_xticks(range(0,181,20));ax.grid(color='#e0e8ed',lw=.7);ax.set_axisbelow(True);ax.tick_params(length=3)
colors=['#a06b3b','#006b9a']
labs=['初始方案','优化方案']
fig,axs=plt.subplots(3,1,figsize=(11,9.1),sharex=True)
fig.subplots_adjust(left=.1,right=.972,top=.89,bottom=.085,hspace=.32)
fig.text(.1,.948,'五目标飞行曲线',weight='bold',fontsize=18)
fig.text(.1,.915,f'每目标 70 Mbit    /    飞行时长 180 s    /    初始方案与第 {best} 轮保留方案',fontsize=10,color='#556d81')
for j,(a,label) in enumerate(zip(axs,['推进功率 (W)','三维飞行速度 (m/s)','飞行高度 (m)'])):
    setup(a);a.set_ylabel(label)
    for k,values in enumerate(profiles):
        a.plot((t[1:]+t[:-1])/2 if j==0 else t,values[j],color=colors[k],lw=1.55 if k else 1.35,ls='-' if k else '--',label=labs[k])
    if j==1:a.set_ylim(bottom=0)
    if j==2:
        a.axhline(60,color='#b74248',ls=':',lw=1.2)
        a.set_ylim(bottom=57)
        a.text(3,60.8,'高度下限 60 m',color='#a53d42',fontsize=9)
    if j==0:fig.legend(*a.get_legend_handles_labels(),ncol=2,loc='upper right',bbox_to_anchor=(.985,.976),frameon=False)
axs[2].set_xlabel('时间 (s)')
fig.text(.1,.016,'推进功率按每 3.125 ms 的推进能耗增量计算，速度为三轴速度的合成值。',fontsize=9,color='#556d81')
fig.savefig(out/'flight.png',dpi=155)
f,axes=plt.subplots(2,1,figsize=(11,4.6),sharex=True)
f.subplots_adjust(left=.1,right=.972,top=.84,bottom=.14,hspace=.26)
f.text(.1,.91,'逐时隙射频发射功率',weight='bold',fontsize=16)
f.text(.97,.91,'时隙长度 1 s    /    功率上限 1 W',ha='right',fontsize=10)
for k,a in enumerate(axes):
    setup(a)
    a.bar(np.arange(180)+.5,profiles[k][3],width=.92,color=colors[k])
    a.axhline(1,color='#b74248',ls=':',lw=1.1);a.set_ylim(0,1.08)
    a.set_ylabel(labs[k]+' (W)')
axes[1].set_xlabel('时间 (s)')
f.savefig(out/'rf.png',dpi=155)
with PdfPages(out/'profiles.pdf') as pdf:pdf.savefig(fig);pdf.savefig(f)
