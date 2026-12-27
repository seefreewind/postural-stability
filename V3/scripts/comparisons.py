from model import *
from scipy.stats import binomtest
from itertools import product
base=Path('../results')
def summary(x,idx):
 x=np.asarray(x);return [np.mean(x),*np.quantile(x[idx].mean(1),[.025,.975])]
res=[]
for db in 'HP':
 q=pd.read_csv(out/(db+'mt_paired.csv')).dropna(subset=['Y11']).set_index('Subject')
 raw=pd.read_csv(base/(db+'inputs.csv'))
 y=q.Y11
 a=q.M1;p=q.M2;f=q.M6
 ids=q.index
 ix=np.random.default_rng(411).integers(0,len(q),(5000,len(q)))
 assert (a>0).all()
 assert np.allclose(p-a,(q.Y10-q.Y00)*(q.Y01-q.Y00)/q.Y00)
 loss=lambda u:abs(np.log(u/y))
 def record(label,x):
  res.append([db,label,len(q),*summary(x,ix),np.median(x)])
 for lab,z in [('add',a),('product',p),('feedback',f)]:
  record(lab,loss(z))
 for lab,z in [('product',p),('feedback',f)]:
  record('add-'+lab,loss(a)-loss(z));record('add-'+lab+'-mm',abs(a-y)-abs(z-y))
  record('wins_vs_'+lab,(loss(a)<loss(z)).astype(float))
 record('correction',abs(np.log(f/p)))
 record('propagated',abs(np.log(a/p)))
 record('baselineElasticity',q.Y00/a)
 # Independent omission of one trial in each input condition, every combination, no target used
 leave=[]
 for c in ['C00','C10','C01']:
  v=np.log(np.vstack([raw[(raw.Subject==i)&(raw.C==c)].AP.values for i in ids]))
  leave.append(np.exp((v.sum(1)[:,None]-v)/2))
 comb=np.array(list(product(range(3),repeat=3)))
 x,b,c=[t[:,comb[:,j]] for j,t in enumerate(leave)]
 A=b+c-x;P=b*c/x
 print('nonpositive omissions',db,(A<=0).sum())
 assert np.min(A)>0
 for typ,dx,dp in [('all',A,P),('base',q.Y10.values[:,None]+q.Y01.values[:,None]-x,(q.Y10*q.Y01).values[:,None]/x)]:
  assert (dx>0).all()
  u=np.log(dx).std(1);v=np.log(dp).std(1)
  record(typ+'_addSD',u);record(typ+'_prodSD',v);record(typ+'_SDdiff',u-v)
 # reproducibility check against stored primary numbers
 assert np.allclose(summary(loss(f)-loss(p),np.random.default_rng(82711+(db=='P')).integers(0,len(q),(5000,len(q)))),pd.read_csv(out/(db+'evaluation.csv')).loc[0,['delta','lower','upper']].to_numpy(float))
r=pd.DataFrame(res,columns='dataset metric n mean low high median'.split())
r.to_csv(out/'contrasts.csv',index=False)
print(r.round(5).to_string(index=False))
