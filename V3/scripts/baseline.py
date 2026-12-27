from model import *
from scipy.stats import bootstrap
rows=[]
for db in 'HP':
 t=pd.read_csv(out/(db+'mt_paired.csv')).dropna(subset=['Y11'])
 n=len(t);ix=np.random.default_rng(411).integers(0,n,(5000,n))
 s=lambda x:abs(np.log(x/t.Y11)).to_numpy()
 for comparator in ['Y01','Y10']:
  v=s(t[comparator]);diff=s(t.M1)-v
  rows.append([db,comparator,v.mean(),diff.mean(),*np.quantile(diff[ix].mean(1),[.025,.975])])
 for name,z in [('add',t.M1),('product',t.M2),('feedback',t.M6)]:
  print(db,name,np.log(z/t.Y11).mean(),np.log(z/t.Y11).std())
 print(db,'proportion with both challenges above baseline',np.mean((t.Y10>t.Y00)&(t.Y01>t.Y00)))
t=pd.DataFrame(rows,columns='db baseline mae delta lo hi'.split())
t.to_csv(out/'carry.csv',index=False);print(t.to_string(index=False))
