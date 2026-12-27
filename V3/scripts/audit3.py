from double import *
import json,hashlib,sys
from collections import defaultdict
files=json.load(open(out/'pds.json'))['files']
assert hashlib.sha256((out/'pds.json').read_bytes()).hexdigest()==open('../results/raw_source_hashes.tsv').readline().split()[1]
groups=defaultdict(list)
meta=pd.read_csv('../results/Pmeta.csv')
for file in files:
 n=file['name']
 if n.endswith(('mkr.txt','grf.txt')):
  groups[file['computed_md5'] or file['supplied_md5']].append(n)
dup=[sorted(v) for v in groups.values() if len(v)>1]
ids=meta.loc[meta.Trial.isin([n[:-7] for pair in dup for n in pair]),'Subject'].unique()
assert len(ids)==1
excluded=ids[0]
assert sum(map(len,groups.values()))==1176 and sorted(dup)==[[f'PDS{excluded:02d}{c}{j}mkr.txt' for c in ['CF','OF']] for j in range(1,4)]
if '--raw' in sys.argv:
 for pair in dup:
  for suffix in ['mkr.txt','grf.txt']:
   x,y=[(Path('../raw')/f/n.replace('mkr.txt',suffix)).read_bytes() for f,n in zip(['sealed','inputs'],pair)]
   assert (x==y)==(suffix=='mkr.txt')
F=np.load(out/'motion.npz')['F']
for pair in dup:
 i,j=[meta.index[meta.Trial==n[:-7]][0] for n in pair]
 assert np.array_equal(F[i,1:],F[j,1:]) and not np.array_equal(F[i,0],F[j,0])
print(dup)
a=pd.read_csv(out/'kin_subject.csv')
a=a[~((a.subject==excluded)&a.condition.isin(['C01','C11']))]
a.to_csv(out/'kin_clean.csv',index=False)
print(a.groupby('condition').median())
rows=[]
for table,keys in [('motion_folds',['fixed','augmented']),('refit_folds',['link','motion'])]:
 x=pd.read_csv(out/(table+'.csv')).groupby(['subject','condition'])[keys].mean().unstack().dropna()
 for skip in [False,True]:
  z=x.drop(excluded) if skip else x
  b,c=[z[k].mean(axis=1).values for k in keys];r=c-b
  idx=np.random.default_rng(22188).integers(0,len(z),(5000,len(z)))
  rows.append([table,len(z),b.mean(),c.mean(),r.mean(),*np.quantile(r[idx].mean(1),[.025,.975]),(r<0).sum()])
  if skip:print(a[a.subject.isin(z.index)].groupby('condition').NRMSE.median())
t=pd.DataFrame(rows,columns='model n base augmented delta lo hi better'.split())
print(t);t.to_csv(out/'motion_audit.csv',index=False)
for band in ['full','low']:
 t=pd.read_csv(out/f'channel_{band}.csv').query('subject!=@excluded')
 print(t.groupby('channel').agg({'loss0':'median','unresolved':'sum'}))
 t.to_csv(out/f'clean_{band}.csv',index=False)
s=pd.read_csv(out/'shared.csv').query('step==.1 and upper==4 and multiplier==1')
assert np.allclose(s.challenge_extra,abs(s.slow_only-s.fast_only)+s.joint_only)
for db,nums in [('H',[4,9]),('P',[1,7])]:
 z=s[s.db==db]
 assert [(z[k]>1e-9).sum() for k in ('joint_cost','joint_only')]==nums
 t=pd.read_csv(out/(db+'mt_paired.csv'))
 print(db,len(t),np.log(t[['M1','M2','M6']].div(t.Y11,axis=0)).mean())
 if db=='H':
  x=t[t.Y11.isna()]
  bounds=(t.d.sum()+np.array([-1,1])*abs(np.log(x.M6/x.M2)).sum())/len(t)
  assert len(t)==160 and np.allclose(bounds,[-.00413541,-.00375523])
  print('bounds',bounds)
m=-collocate([13,3.5,6,.14],26).real
p=[h(m)+m*d(m),d(m),7,.14]
H2=np.exp(-.14*m)*(-2-2*.14*(.4-2*m)+.14**2*(7+.4*m-m*m))
def dk(f):
 z=2j*np.pi*f
 return np.exp(-.14*z)/D(z,p)
L=abs(H2)*refined_max(lambda f:abs(2*(dk(f)*(.14+derivative(2j*np.pi*f,p))).imag))
assert abs(L-1.532602)<1e-5
print('slope coefficient',L)
