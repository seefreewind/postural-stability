from dynamics import *
from functools import lru_cache
from features import mt
@lru_cache(None)
def library(a):
 t=pd.read_csv(out/'roots.csv')
 t=t[(t.a==a)&(t.tau==.14)&(t.M>=.10)].reset_index(drop=True)
 return t.iloc[:,:4].values,t.M.values
def ps(f,P,h=.94,fc=.45):
 return power(f,np.array(P).T[:,:,None],h,fc)
def centered(x):
 return x-x.mean(axis=-1,keepdims=True)
def loss(s,a,T=60,h=.94):
 f=np.arange(s.shape[-1])/T
 mask=(f>=.05)&(f<=4)
 g=ps(f[mask],library(a)[0],h)
 y=centered(np.log(np.maximum(s[...,mask],1e-25)))
 z=centered(np.log(g))
 return np.maximum(0,((y*y).sum(-1,keepdims=True)+(z*z).sum(-1)-2*y@z.T)/mask.sum())
def range_pair(A,B,a,b,eps):
 # Joint budget over independent conditional grids with shared delay and damping.
 u,v=library(a)[1],library(b)[1]
 order=np.argsort(v)
 V=v[order]
 A=A-A.min(1,keepdims=True);B=B-B.min(1,keepdims=True)
 result=[]
 for x,y in zip(A,B[:,order]):
  ok=x<=eps
  jj=np.argsort(y); k=np.searchsorted(y[jj],eps-x[ok],side='right')-1
  low=V[np.minimum.accumulate(jj)[k]]-u[ok]
  high=V[np.maximum.accumulate(jj)[k]]-u[ok]
  result.append([low.min(),high.max()])
 return np.array(result).T
def factor(p,h,T=60,fc=.45):
 # Expected demeaned variance for one-sided unit-input PSD, including finite-window loss of DC
 f=np.arange(.0005,50,.001)
 return np.sqrt(np.sum(power(f,p,h,fc)*(1-(np.sinc(f*T)/np.sinc(f/100))**2))*.001)
def predict(Y,S,h,T=60):
 pp=[]; amp=[];fits=[]
 for y,s,a in zip(Y,S,(6,6,7)):
  library_p,m=library(a)
  L=loss(s,a,T,h)
  i=L.argmin();p=library_p[i]
  pp.append(p);amp.append(y/factor(p,h,T));fits.extend([*p[:2],m[i],L[i]])
 k,d=(pp[1]*pp[2]/pp[0])[:2]
 p=[k,d,7,.14]
 m2=Y[1]*Y[2]/Y[0]
 reason='ok'
 if not(8<=k<=20 and 2<=d<=6):reason='outside_grid'
 elif critical(p)<=.14 or -collocate(p).real<.10:reason='insufficient_margin'
 return [m2,amp[1]*amp[2]/amp[0]*factor(p,h,T) if reason=='ok' else m2,reason,k,d,*fits]
