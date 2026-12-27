from refine import *
from scipy.optimize import differential_evolution
# Net over the full rectangular region, then compare predicted errors, without changing original estimates
t=pd.read_csv(out/'continuous.csv')
rows=[]
for c in 'HP':
 paired=pd.read_csv(out/(c+'mt_paired.csv')).dropna(subset=['Y11']).set_index('Subject')
 ids,spec=empirical(c)
 for wide in [False,True]:
  tab=t[(t.dataset==c)&(t.wider==wide)]
  for pid in ids:
   g=tab[tab.id==pid].set_index('condition')
   r=paired.loc[pid]
   h=r.Height*.55
   def fit(name):
    k,d=g.loc[name,['k','d']].to_numpy(float)
    return np.array([k,d,6 if name in ('C00','C10') else 7,.14])
   p,q,z=[fit(name) for name in ('C00','C10','C01')]
   k,d=(q*z/p)[:2]
   m=[k,d,7,.14]
   ok=(7.01<=k<=26 and 1<=d<=8) if wide else (8<=k<=20 and 2<=d<=6)
   ok=ok and critical(m)>.14 and -collocate(m).real>=.10
   val=r.M2
   if ok:val*=factor(p,h)*factor(m,h)/(factor(q,h)*factor(z,h))
   rows.append([c,pid,wide,ok,val,abs(np.log(val/r.Y11)),abs(np.log(r.M2/r.Y11)),abs(np.log(r.M1/r.Y11))])
dst=pd.DataFrame(rows,columns='db id wide success pred error product add'.split())
dst.to_csv(out/'continuous_pred.csv',index=False)
print(dst.groupby(['db','wide']).agg({'success':'sum','error':'mean','product':'mean','add':'mean'}))
# Constrained global search for a lower spectral equivalence threshold, evaluated independently at finer resolution.
def right(p):
 return -collocate(p,14).real
def slopes(z,p):
 k,d,a,t=p
 return ((2*z+.4+(d-t*(k+d*z))*np.exp(-t*z))/D(z,p)).imag
def objective(x,gap,z):
 p=[x[0],x[1],7,.14];q=[x[2],x[3],7,.14]
 if min(critical(p),critical(q))<=.145:return 50.
 m=right(p);n=right(q)
 penalty=max(0,.1-m)+max(0,m-base+gap)+max(0,base+gap-n)
 return max(abs(slopes(z,p)-slopes(z,q)))+100*penalty
def refined(x):
 f=np.linspace(.05,5,50001);z=2j*np.pi*f
 p=[x[0],x[1],7,.14];q=[x[2],x[3],7,.14]
 return [-collocate(p,26).real,-collocate(q,26).real,max(abs(slopes(z,p)-slopes(z,q)))]
base=-collocate([13,3.5,6,.14],26).real
z=np.linspace(.05,5,501)*2j*np.pi
found=[]
for row in pd.read_csv(out/'opposite.csv').itertuples():
 initial=[row.kpL,row.kdL,row.kpH,row.kdH]
 for seed in (2029,2047,2053):
  gap=row.gap
  res=differential_evolution(objective,[(8,20),(2,6)]*2,args=(gap+.0002,z),x0=initial,maxiter=80,popsize=8,seed=seed,tol=1.e-6,polish=False)
  lo,hi,L=refined(res.x)
  ok=lo>=.1 and lo<=base-gap and hi>=base+gap and L<row.refined
  found.append([gap,seed,row.refined,*res.x,lo,hi,L,ok,res.success,res.nfev])
  print(gap,seed,L,ok,flush=True)
 d=pd.DataFrame(found,columns='gap seed grid k1 d1 k2 d2 M1 M2 L improvement converged nfev'.split())
 d.to_csv(out/'search.csv',index=False)
