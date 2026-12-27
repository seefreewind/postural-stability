from model import *
from scipy.spatial.distance import pdist,squareform
from scipy.optimize import minimize_scalar
from scipy.linalg import svdvals
def maxslope(p,q):
 def slope(f):
  s=2j*np.pi*f
  def ratio(t):
   k,d,a,u=t
   return (2*s+.4+(d-u*(k+d*s))*np.exp(-u*s))/D(s,t)
  return np.abs((ratio(p)-ratio(q)).imag)
 f=np.linspace(.05,5,50001);v=slope(f);inds=np.where((v[1:-1]>v[:-2])&(v[1:-1]>v[2:]))[0]+1
 return max([v[0],v[-1]]+[-minimize_scalar(lambda x:-slope(x),bounds=(f[i-1],f[i+1]),method='bounded').fun for i in inds])
P,M=library(7);A,U=library(6)
base=np.argmin(abs(U-1.5));m=U[base]
f=np.linspace(.05,5,2001)
logg=np.log([G2(f,p) for p in P])
slope=np.gradient(logg,f*2*np.pi,axis=1)
dist=squareform(pdist(slope,'chebyshev'))/2
rows=[]
for gap in [.1,.25,.5,.75,1,1.25]:
 ok=(M[:,None]<=m-gap)&(M[None,:]>=m+gap)
 if not ok.any():continue
 i,j=np.unravel_index(np.where(ok,dist,np.inf).argmin(),dist.shape)
 rows.append([gap,*A[base],m,*P[i],M[i],*P[j],M[j],dist[i,j],maxslope(P[i],P[j])])
df=pd.DataFrame(rows,columns=['gap']+[k+n for n in ['0','L','H'] for k in ['kp','kd','a','tau','M']]+['grid','refined'])
df.to_csv(out/'opposite.csv',index=False)
print(df.to_string(index=False))
# Quantify transfer-model mismatch without reporting individuals' direction
from predict import inputs
def profile(c):
 D0,S0=inputs(c);D1,S1=inputs(c,'sealed')
 meta=pd.read_csv(out/(c+'meta.csv')).drop_duplicates('Subject').set_index('Subject')
 epsilon=pd.read_csv(out/'formal_epsilon.csv').epsilon.iloc[0]
 rows=[]
 for subject,g in D1.groupby('Subject'):
  h=meta.loc[subject].Height*.55
  x=S0['mt'][D0[(D0.Subject==subject)&(D0.C=='C00')].index].mean(0)
  y=S1['mt'][g.index].mean(0)
  f=np.arange(len(x))/60;mask=f>=.05
  for label,tau,a,fc in [('default',.14,7,.45),('earlier',.11,7,.45),('later',.17,7,.45),('softer',.14,7.8,.45),('redder',.14,7,.2)]:
   def fit(z,a):
    p,m=subgrid(a,tau)
    shape=np.log(ps(f[mask],p,h,fc))
    L=(centered(np.log(z[mask]))-centered(shape))**2
    return L.mean(1),m
   u,m0=fit(x,6);v,m1=fit(y,a)
   mass=u[:,None]+v[None,:]-u.min()-v.min()
   ok=mass<=epsilon
   dif=(m1[None,:]-m0[:,None])[ok]
   rows.append([subject,label,u.min(),v.min(),len(dif),np.ptp(dif),float(dif.min()<=0<=dif.max()),np.sign(dif.min()) if dif.min()>0 or dif.max()<0 else 0])
 d=pd.DataFrame(rows,columns='id scenario loss0 loss1 pairs width unresolved sign'.split())
 d['changed']=d.sign!=d.groupby('id').sign.transform('first')
 summary=d.groupby('scenario').agg(n=('id','size'),loss0=('loss0','median'),loss1=('loss1','median'),pairs=('pairs','median'),width=('width','median'),unresolved=('unresolved','sum'),changed=('changed','sum'))
 summary.to_csv(out/(c+'profile.csv'))
 print(c,summary.to_string())
@lru_cache(None)
def subgrid(a,tau):
 if a in (6,7) and tau==.14:return library(a)
 p=grid(a);p[:,3]=tau
 vals=np.array([-collocate(row).real for row in p])
 return p[vals>=.10],vals[vals>=.10]
for c in 'HP':profile(c)
