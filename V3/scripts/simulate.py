from model import *
from scipy.signal import sosfiltfilt
import sys
# Frozen calibration and testing. Parameter combinations stratified by grid index.
def simulate(rng,p,n=6000,fc=.45,noise=0,mode='normal'):
 # Continuous spectral response sampled on a double-length grid then cropped
 f=np.fft.rfftfreq(n*2,.01)
 S=ps(f,p,fc=fc)
 if mode=='equal':
  left=ps(f,np.array([[11.,4.,6.,.14]]))
  right=ps(f,np.array([[11.,4.25,6.,.14]]))
  assert np.allclose(S,left) or np.allclose(S,right)
  S=np.broadcast_to(np.sqrt(left*right),S.shape)
 if noise:S+=noise*S.mean(1,keepdims=True)*filtering(f)/filtering(f).mean()
 S=S/S.mean(1,keepdims=True)
 x=rng.normal(size=(len(p),3,n*2))
 return np.fft.irfft(np.fft.rfft(x)*np.sqrt(S[:,None,:]),axis=-1)[:,:,:n]
def time_sim(rng,p,intermittent=False):
 # Independent midpoint integrator for fixed .14 s delay with OU torque.
 n=len(p);k,d,a,t=p.T
 dt=.005;rho=np.exp(-2*np.pi*.45*dt)
 x=np.zeros((29,n));v=x.copy()
 q=np.zeros(n);y=np.zeros((n,8000))
 for j in range(16000):
  u=j%29;w=(j+1)%29
  control=k*x[w]+d*v[w]
  if intermittent:control*=float(j%100<75)/.75
  q=rho*q+np.sqrt(1-rho*rho)*rng.standard_normal(n)
  acc=a*x[u]-.4*v[u]-control+q
  x[w]=x[u]+dt*(v[u]+dt*acc/2)
  v[w]=v[u]+dt*(acc+dt*(a*v[u]-.4*acc)/2)
  if j%2==0:y[:,j//2]=x[u]-1.15*.94/9.81*acc
 return sosfiltfilt(butter(2,10,fs=100,output='sos'),y)[:,2000:].reshape(-1,3,6000)
def batch(rng,N,scenario,phase):
 p,m=library(6);b=7 if scenario in ['gain','stiff','combined','excess'] else 6
 q,v=library(b)
 train=phase=='cal'
 def choose(P,n):return rng.choice(np.flatnonzero((np.arange(len(P))%3==0)==train),n)
 i=choose(p,N);j=choose(q,N)
 if scenario in ['unchanged','scale','colour','delay','floor','time','switch']:j=i.copy()
 if scenario=='stiff':
  ok=np.where((p[:,0]>=9)&(p[:,1]>=3.25)&(p[:,0]<=15)&(np.arange(len(p))%3!=0))[0]
  i=rng.choice(ok,N);j=np.array([np.argmin(((q[:,:2]-w[:2])**2).sum(1)) for w in p[i]])
 if scenario=='equal':
  i=np.full(N,np.argmin(((p[:,:2]-[11,4])**2).sum(1)))
  j=np.full(N,np.argmin(((q[:,:2]-[11,4.25])**2).sum(1)))
 A=p[i]; B=q[j].copy();delta=v[j]-m[i]
 if scenario in ['delay','combined','excess']:
  if scenario=='excess': B[:,2]=7.8
  else:B[:,3]=.18
  good=np.array([critical(w)>w[3]+.008 for w in B])
  B[~good]=B[good][rng.integers(good.sum(),size=(~good).sum())]
  if scenario=='delay':
   i=np.array([np.argmin(((p[:,:2]-w[:2])**2).sum(1)) for w in B]);A=p[i]
  delta=np.array([-collocate(w).real for w in B])-m[i]
 if scenario in ['time','switch']:
  X=time_sim(rng,np.repeat(A,3,axis=0))
  Y=time_sim(rng,np.repeat(B,3,axis=0),scenario=='switch')
 else:
  X=simulate(rng,A,mode=scenario)
  Y=simulate(rng,B,fc=.20 if scenario in ['colour','combined'] else .45,noise=.2 if scenario=='floor' else 0,mode=scenario)
  if scenario=='scale':Y*=2
 if scenario=='switch':delta[:]=np.nan
 return mt_cache(X),mt_cache(Y),i,j,b,delta
def mt_cache(x):
 return {t:mt(x[:,:,:100*t]) for t in durations}
def scores(phase,scenario,N,seed):
 rng=np.random.default_rng(seed);acc={}
 for l in range(0,N,50):
  X,Y,i,j,b,delta=batch(rng,min(50,N-l),scenario,phase)
  for T in durations:
   for r in reps:
    A=loss(X[T][:,:r].mean(1),6,T);B=loss(Y[T][:,:r].mean(1),b,T)
    idx=np.arange(len(i))
    L=A[idx,i]-A.min(1)+B[idx,j]-B.min(1)
    if phase=='cal':val=L[:,None]
    else:
     lo,hi=range_pair(A,B,6,b,eps[T,r])
     val=np.c_[delta,lo,hi,A.min(1),B.min(1)]
    acc.setdefault((T,r),[]).append(val)
 return {key:np.vstack(val) for key,val in acc.items()}
def report(data,name):
 rows=[]
 for (T,r),a in data.items():
  d,lo,hi,L1,L2=a.T
  for group,keep in [('all',np.ones(len(d),bool)),('large',abs(d)>=.50),('small',(abs(d)>0)&(abs(d)<.50)),('unchanged',d==0)]:
   if not keep.any():continue
   n=keep.sum()
   vals=[np.isfinite(lo+hi),(lo<=d+1e-9)&(hi>=d-1e-9),((hi<0)&(d<0))|((lo>0)&(d>0)),hi<0,lo>0,(lo<=0)&(hi>=0)]
   rows.append([name,T,r,group,n,*[u[keep].mean() for u in vals],np.median((hi-lo)[keep]),np.mean(L2[keep])])
 return rows
if __name__=='__main__':
 phase=sys.argv[1]; N=100 if phase.startswith('pilot') else 1000
 durations=[60,45,30];reps=[3,2,1]
 seed=231090 if phase.startswith('pilot') else 851320
 cal=scores('cal','gain',N,seed)
 eps={k:np.quantile(v,.95,method='higher') for k,v in cal.items()}
 print('eps',eps)
 pd.DataFrame([[*k,v] for k,v in eps.items()],columns=['seconds','reps','epsilon']).to_csv(out/(phase+'_epsilon.csv'),index=False)
 rows=[]
 for ii,name in enumerate(['gain','feedback','unchanged','scale','colour','delay','stiff','combined','excess','floor','equal','time','switch']):
  if ii>=2:durations=[60];reps=[3]
  data=scores('test',name,N,seed+100+ii)
  rows+=report(data,name)
  print(name,rows[-1],flush=True)
  np.savez_compressed(out/(phase+'_'+name+'.npz'),**{str(k):v for k,v in data.items()})
  df=pd.DataFrame(rows,columns='scenario seconds repeats subgroup n success coverage correct decline increase unknown medianWidth loss'.split())
  df.loc[df.scenario=='switch',['coverage','correct']]=np.nan
  for col in ['coverage','correct','decline','unknown']:
   freq=df[col];nn=df.n
   mid=(freq+1.96**2/(2*nn))/(1+1.96**2/nn)
   err=1.96*np.sqrt(freq*(1-freq)/nn+1.96**2/(4*nn**2))/(1+1.96**2/nn)
   df[col+'_lo']=mid-err;df[col+'_hi']=mid+err
  df.to_csv(out/(phase+'_sim.csv'),index=False)
