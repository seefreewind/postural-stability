from model import *
from simulate import simulate
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import chi2
import time
f=np.arange(3,241)/60
w=2*np.pi*f
s=1j*w
mask=filtering(f)/(1+(f/.45)**2)
eps=pd.read_csv(out/'formal_epsilon.csv').epsilon.iloc[0]
rng=np.random.default_rng(734192)
def shape(P):
 return -2*np.log(np.abs(D(s,P.T[:,:,None])))
def sample(a,n):
 p=[];m=[]
 while len(p)<n:
  z=np.array([rng.uniform(8,20),rng.uniform(2,6),a,.14])
  if critical(z)<=.145:continue
  v=-collocate(z).real
  if v>=.1:p.append(z);m.append(v)
 return np.array(p),np.array(m)
def designs(a,scale):
 if scale==1:return library(a)
 p=np.array([[k,d,a,.14] for k in np.linspace(8,20,24*scale+1) for d in np.linspace(2,6,16*scale+1)])
 p=p[np.array([critical(x)>.145 for x in p])]
 m=np.array([-collocate(x).real for x in p])
 return p[m>=.1],m[m>=.1]
def profile(A,B,u,v,e):
 # lower and upper projected differences, plus whether signs appear on fine grid
 ag=A-A.min(1,keepdims=True);bg=B-B.min(1,keepdims=True)
 rows=[]
 for x,y in zip(ag,bg):
  ok=x<=e
  j=np.argsort(y);q=np.searchsorted(y[j],e-x[ok],side='right')-1
  rows.append([(np.minimum.accumulate(v[j])[q]-u[ok]).min(),(np.maximum.accumulate(v[j])[q]-u[ok]).max()])
 return np.array(rows).T
def resid(S,h):
 return np.log(S[:,3:])-np.log(mask)-2*np.log(1+1.15*h[:,None]*w**2/9.81)
def distance(Y,Z):
 a=centered(Y);b=centered(Z)
 return ((a*a).mean(1)[:,None]+(b*b).mean(1)[None,:]-2*(a@b.T)/a.shape[-1])
def empirical(c):
 df=pd.read_csv('../results/'+c+'meta.csv').drop_duplicates('Subject').set_index('Subject')
 ids=pd.read_csv(out/(c+'mt_paired.csv')).dropna(subset=['Y11']).Subject.to_numpy()
 vals=[]
 for part,cond in [('inputs','C00'),('inputs','C10'),('inputs','C01'),('sealed','C11')]:
  a=pd.read_csv('../results/'+c+part+'.csv')
  S=np.load('../results/'+c+part+'.npz')['mt']
  y=np.array([S[a[(a.Subject==i)&(a.C==cond)].index].mean(0) for i in ids])
  vals.append(resid(y,df.loc[ids].Height.to_numpy()*.55))
 return ids,vals
def local(y,a,starts,expand=False):
 base=s*s+.4*s-a;lag=np.exp(-.14*s)
 box=[(a+.01,26),(1,8)] if expand else [(8,20),(2,6)]
 def objective(x):
  p=base+(x[0]+s*x[1])*lag
  r=centered(y+np.log(np.abs(p)**2))
  return np.mean(r*r),4*np.real(np.array([r@(lag/p),r@(lag*s/p)]))/len(f)
 best=None
 for x in starts:
  trial=minimize(objective,x[:2],method='L-BFGS-B',jac=True,bounds=box)
  param=[*trial.x,a,.14]
  if trial.success and critical(param)>.145 and (best is None or trial.fun<best[0]):
   m=-collocate(param).real
   if m>=.1:best=[trial.fun,*trial.x,m,True]
 if best is None or best[0]>objective(starts[0])[0]+1e-10:
  best=[objective(starts[0])[0],*starts[0][:2],-collocate(starts[0]).real,False]
 return best+[any(abs(val-lim)<1e-5 for val,pair in zip(best[1:3],box) for lim in pair)]
def main():
 n=1000
 params={};true={};obs=[];period=[]
 for a in [6,7]:
  params[a],true[a]=sample(a,n)
  spec=np.vstack([mt(simulate(rng,p)).mean(1) for p in np.split(params[a],20)])
  obs.append(resid(spec,np.full(n,.94)))
  # Separate experiment: three independent complex Gaussian replicates per frequency.
  period.append(np.exp(shape(params[a]))*rng.gamma(3,1/3,size=(n,len(f))))
 delta=true[7]-true[6]
 meta={c:empirical(c) for c in 'HP'}
 summaries=[];continuous=[]
 for scale in (1,2,4):
  libraries=[designs(a,scale) for a in (6,7)]
  (p,u),(q,v)=libraries
  shapes=[shape(p),shape(q)]
  def evaluate(tag,ys,ids):
   A,B=[distance(y,z) for y,z in zip(ys,shapes)]
   lo,hi=profile(A,B,u,v,eps)
   vals=pd.DataFrame(dict(id=ids,lo=lo,hi=hi,width=hi-lo,unresolved=(lo<=0)&(hi>=0),point=v[B.argmin(1)]-u[A.argmin(1)],loss=A.min(1)+B.min(1)))
   if tag=='offgrid':
    vals['true']=delta;vals['covered']=(lo<=delta)&(hi>=delta)
    vals['large']=abs(delta)>=.5;vals['correct']=((hi<0)&(delta<0))|((lo>0)&(delta>0))
   vals.to_csv(out/f'{tag}_grid{scale}.csv',index=False)
   summaries.append([tag,scale,len(u),len(v),len(ids),vals.width.median(),vals.unresolved.mean(),vals.loss.median(),vals.covered.mean() if tag=='offgrid' else None,vals[vals.large].correct.mean() if tag=='offgrid' else None])
  evaluate('offgrid',obs,np.arange(n))
  for c,(ids,ys) in meta.items():evaluate(c,[ys[0],ys[3]],ids)
  print('grid',scale,summaries[-3:],flush=True)
  if scale<=4:
   # Nuisance amplitude eliminated by the analytic MLE for each candidate.
   L=[]
   for t,z in zip(period,shapes):
    L.append(3*(len(f)*np.log(t@np.exp(-z).T/len(f))+z.sum(1)))
   lo,hi=profile(*L,u,v,chi2.ppf(.95,1)/2)
   pd.DataFrame(dict(true=delta,lo=lo,hi=hi,point=v[L[1].argmin(1)]-u[L[0].argmin(1)])).to_csv(out/f'likelihood{scale}.csv',index=False)
   print('profile LR range',scale,np.mean((lo<=delta)&(hi>=delta)),np.median(hi-lo),flush=True)
  if scale==4:
   for c,(ids,ys) in meta.items():
    for j,y in enumerate(ys):
     a=6 if j<2 else 7;P=p if a==6 else q
     A=distance(y,shapes[int(a==7)])
     for ix,(pid,row) in enumerate(zip(ids,y)):
      x=P[A[ix].argmin()]
      starts=[x,[9,3],[13,4],[18,5]]
      for expanded in (False,True):
       best=local(row,a,starts,expanded)
       continuous.append([c,pid,['C00','C10','C01','C11'][j],expanded,A[ix].min(),*best])
 pd.DataFrame(summaries,columns='dataset refinement firm foam n medWidth unresolved medLoss coverage recovery'.split()).to_csv(out/'refinement.csv',index=False)
 z=pd.DataFrame(continuous,columns='dataset id condition wider gridloss loss k d M optimised edge'.split())
 z.to_csv(out/'continuous.csv',index=False)
 print(z.groupby(['dataset','condition','wider']).agg({'optimised':'sum','edge':'sum','loss':'median'}))
if __name__=='__main__':main()
