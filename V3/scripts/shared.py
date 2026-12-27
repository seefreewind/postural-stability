from refine import *
from scipy.optimize import linprog
def threshold(low,high,G,x):
 # allowed increments of z = log power after removing the common reference
 inc=np.diff(G,axis=1)
 lower=inc.max(0);upper=inc.min(0)
 H=np.r_[0,np.cumsum(lower)];U=np.r_[0,np.cumsum(upper)]
 i,j=np.triu_indices(len(x),1)
 return max(0.,np.max((lower-upper)/(2*np.diff(x))),np.max((H[j]-H[i]+low[i]-high[j])/(x[j]-x[i])),np.max((low[j]-high[i]-U[j]+U[i])/(x[j]-x[i])))
def check_lp(low,high,G,x):
 A=np.diff(np.eye(len(x)),axis=0)
 mat=np.r_[np.c_[A,-np.diff(x)],np.c_[-A,-np.diff(x)]]
 sol=linprog(np.r_[np.zeros(len(x)),1],np.tile(mat,(len(G),1)),np.hstack([np.r_[np.diff(g),-np.diff(g)] for g in G]),bounds=[*zip(low,high),(0,None)],method='highs')
 assert sol.success and abs(sol.fun-threshold(low,high,G,x))<1e-7
rng=np.random.default_rng(412)
for _ in range(75):
 x=np.sort(rng.uniform(.6,25,15));low=rng.normal(size=len(x))
 check_lp(low,low+rng.random(len(x)),rng.normal(size=(rng.integers(1,5),len(x))),x)
base=[13,3.5,6,.14]
pair=np.array([[10.5,5,7,.14],[9.5,3.25,7,.14]])
rows=[]
for c in 'HP':
 t=pd.read_csv(out/(c+'mt_paired.csv')).dropna(subset=['Y11'])
 arr=[]
 for part,cond in [('inputs','C00'),('sealed','C11')]:
  meta=pd.read_csv('../results/'+c+part+'.csv');S=np.load('../results/'+c+part+'.npz')['mt']
  arr.append([resid(S[meta[(meta.Subject==r.Subject)&(meta.C==cond)].index],np.repeat(.55*r.Height,3)) for r in t.itertuples()])
 for step,top in [(6,4),(12,4),(6,1)]:
  keep=np.arange(6,top*60+1,step)-3
  x=2*np.pi*f[keep]
  g0=shape(np.array([base]))[:,keep];g=shape(pair)[:,keep]
  for sid,A,B in zip(t.Subject,*arr):
   def calc(S,G,k):
    u=S[:,keep].max(0);l=S[:,keep].min(0)
    a=(u+l)/2-k*(u-l)/2;b=(u+l)/2+k*(u-l)/2
    if k==1 and sid==t.Subject.iloc[0]:check_lp(a,b,G,x)
    return threshold(a,b,G,x)
   for k in [0,1,2]:
    b0=calc(A,g0,k);x1=calc(B,g[:1],k);x2=calc(B,g[1:],k);s=max(b0,x1);v=max(b0,x2)
    alone=calc(B,g,k);both=max(b0,alone);assert both+1e-10>=max(s,v)
    rows.append([c,sid,step/60,top,k,b0,s,v,min(s,v),max(s,v),both,both-min(s,v),alone,alone-min(x1,x2),x1,x2,both-max(s,v),alone-max(x1,x2)])
d=pd.DataFrame(rows,columns='db id step upper multiplier baseline slow fast either separate shared premium challenge challenge_extra slow_only fast_only joint_cost joint_only'.split())
d.to_csv(out/'shared.csv',index=False)
print(d.groupby(['db','step','upper','multiplier'])[['either','separate','shared','premium']].median().round(5))
print(d.query('multiplier==1 and upper==4 and step==.1').groupby('db').shared.quantile([.25,.5,.75]))
