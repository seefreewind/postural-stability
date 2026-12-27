"""Exploratory deterministic envelopes, not simultaneous confidence intervals."""
from refine import *
def required(z,w):
 # z is repeated trial log spectra after removing a fixed reference and observation numerator.
 # w contains log mechanical shapes without the pressure numerator.
 L=z.min(0);U=z.max(0);c=(L+U)/2;d=(U-L)/2
 i,j=np.triu_indices(z.shape[1],1)
 delta=np.abs((c[i]-c[j])-(w[:,i]-w[:,j]))
 return np.array([np.maximum(0,(delta-s*(d[i]+d[j]))/(2*np.pi*(freq[j]-freq[i]))).max(1) for s in (0,1,2)])
def best(u,v,A,B,gap):
 # Membership requires common Lipschitz allowance, independent inputs and scales.
 I=np.argsort(v)
 vp=v[I]; b=B[I]
 low=np.searchsorted(vp,u-gap,side='right')-1
 high=np.searchsorted(vp,u+gap,side='left')
 m=low>=0;n=high<len(v)
 return (np.minimum.reduce(np.maximum(A[m],np.minimum.accumulate(b)[low[m]])),
 np.minimum.reduce(np.maximum(A[n],np.minimum.accumulate(b[::-1])[::-1][high[n]])))
def simulate_band(c,step,upper):
 global freq
 P,u=library(6);Q,v=library(7)
 knot=np.arange(6,int(60*upper)+1,step);freq=knot/60
 tab=pd.read_csv(out/(c+'mt_paired.csv')).dropna(subset=['Y11'])
 shapes=[shape(p)[:,knot-3] for p in (P,Q)]
 cond=[]
 for i,(name,part) in enumerate([('C00','inputs'),('C11','sealed')]):
  df=pd.read_csv('../results/'+c+part+'.csv');S=np.load('../results/'+c+part+'.npz')['mt']
  data=[]
  for row in tab.itertuples():
   ids=df[(df.Subject==row.Subject)&(df.C==name)].index
   assert len(ids)==3
   z=resid(S[ids],np.repeat(.55*row.Height,3))[:,knot-3]
   data.append(required(z,shapes[i]))
  cond.append(data)
 records=[]
 for sid,As,Bs in zip(tab.Subject,*cond):
  for k,(A,B) in enumerate(zip(As,Bs)):
   l,h=best(u,v,A,B,.5)
   if sid==tab.Subject.iloc[0]:
    cost=np.maximum(A[:,None],B)
    assert np.isclose(l,cost[v[None,:]-u[:,None]<=-.5].min()) and np.isclose(h,cost[v[None,:]-u[:,None]>=.5].min())
   records.append([c,sid,step/60,upper,k,max(min(A),min(B)),l,h,max(l,h)])
 return records
allrows=[]
for c in 'HP':
 for step,upper in [(6,4),(12,4),(6,1)]:
  allrows+=simulate_band(c,step,upper)
t=pd.DataFrame(allrows,columns='db id spacing upper multiplier anyFit slower faster both'.split())
t.to_csv(out/'compatibility.csv',index=False)
print(t.groupby(['db','spacing','upper','multiplier'])[['anyFit','slower','faster','both']].median().round(4).to_string())
for db in 'HP':
 a=t.query("db==@db and spacing==.1 and upper==4 and multiplier==1")
 print(db,a.both.quantile([.25,.5,.75]),'coincide',sum(np.isclose(a.anyFit,a.both)), 'increment',(a.both-a.anyFit).median())
