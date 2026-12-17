"""Extra fine mesh plus interpolation of internal local minima (numerical check only)."""
from solver import *
from scipy.optimize import minimize_scalar
from scipy.interpolate import CubicHermiteSpline
hist=pd.read_csv(paths.history)
rows=[]
for rnd in sorted({3,len(hist)-1}):
    if rnd>=len(hist):continue
    row=hist.iloc[rnd]
    s=Whole(paths.root/row.plan)
    u=np.load(paths.p2(rnd)/'U.npy')
    J=1280
    rr=replay(u,J)
    G=grid(rr.fine,J,s.links)[0]
    for a in (0,1):
        def margin(q,n):
            h=s.isac._comm_channel(q,False)[0] if a==0 else s.isac._sense_channel(q,s.plan.sense_target[n],False)[0]
            w=s.links[3][n]
            ratio=abs(h.conj()@w[a])**2/((1+abs(h.conj()@w[1-a])**2)*s.links[-1][n,a])
            return 10*np.log10(ratio)
        for n in np.where(s.links[2][:,a]>=0)[0]:
            x=rr.fine[n*J:(n+1)*J+1]
            g=G[n,:,a]
            j=g.argmin()
            best=margin(x[j,[0,1,2,6,7,8]],n);t=j/J
            for i in np.flatnonzero((g[1:-1]<g[:-2])&(g[1:-1]<=g[2:]))+1:
                ix=np.arange(i-1,i+2)
                h=CubicHermiteSpline(ix/J,x[ix][:,[0,1,2,6,7,8]],x[ix][:,[3,4,5,9,10,11]])
                sol=minimize_scalar(lambda v:margin(h(v),n),bounds=(ix[0]/J,ix[-1]/J),method='bounded',options={'xatol':1e-11})
                if sol.fun<best:best,t=sol.fun,sol.x
            rows.append(dict(iteration=rnd,link=['comm','sense'][a],slot=n+1,offset=t,margin_db=best))
    print(rnd,rr.stats)
df=pd.DataFrame(rows)
df.to_csv(paths.analysis/'refined.csv',index=False)
print(df.loc[df.groupby(['iteration','link']).margin_db.idxmin()])
