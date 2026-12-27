from refine import *
meta=pd.read_csv('../results/Pmeta.csv')
data=np.load(out/'motion.npz')
F,S=data['F'],data['S']
assert len(F)==len(meta) and np.isfinite(F[:,1:,0]).all(1).sum()==574
# Power-domain comparisons. The same log-shape tolerance is a sensitivity setting, not a CI.
f0=np.arange(241)/60
cfit=(f0>=.1)&(f0<1)
rows=[];dst=[];narrow=[];calib=[]
for (sub,c),g in meta.groupby(['Subject','C']):
 ids=g.index[np.isfinite(F[g.index,1:,0]).all(1)]
 if len(ids)!=3:continue
 h=g.Height.iloc[0]*.55
 w0=2*np.pi*f0
 mech=1+1.15*h*w0**2/9.81
 a=6 if c in ('C00','C10') else 7
 p,m=library(a)
 Z=shape(p)
 cop=distance(resid(S[ids,0].mean(0)[None,:],np.array([h])),Z)[0]
 cog=distance(np.log(S[ids,1,3:].mean(0)/mask)[None,:],Z)[0]
 dst.append((sub,c,cop,cog))
 keep=f<=1
 cn=distance(resid(S[ids,0].mean(0)[None,:],np.array([h]))[:,keep],Z[:,keep])[0]
 gn=distance(np.log(S[ids,1,3:].mean(0)/mask)[None,keep],Z[:,keep])[0]
 narrow.append((sub,c,cn,gn))
 for t in ids:
  train=ids[ids!=t]
  def design(ind):
   Y,X,H,K=F[ind].transpose(1,0,2)[:,:,cfit]
   u=w0[cfit]**2*h/9.81
   return (Y-X*mech[cfit]).ravel(),np.c_[(H*u).ravel(),(K*u).ravel()]
  y,x=design(train)
  z,v=design([t])
  # fit real weights of acceleration proxies with ridge after unit-norm scaling
  scale=np.linalg.norm(x,axis=0)
  assert min(scale)>0
  x=x/scale
  coef=np.linalg.solve((x.conj().T@x).real+.01*np.eye(2),(x.conj().T@y).real)
  denom=np.linalg.norm(F[t,0,cfit])
  def accel(ind):
   return (F[ind,1][:,cfit]*(mech[cfit]-1)).ravel()
  b=accel(train);e=accel([t])
  def extra(W,T):
   norm=np.linalg.norm(W,axis=0);Z0=W/norm
   beta=np.linalg.solve((Z0.conj().T@Z0).real+.01*np.eye(W.shape[1]),(Z0.conj().T@y).real)
   return np.linalg.norm(z-T/norm@beta)/denom
  calib.append([sub,c,g.loc[t,'Trial'],extra(b[:,None],e[:,None]),extra(np.c_[b,x*scale],np.c_[e,v])])
  rows.append([sub,c,g.loc[t,'Trial'],np.linalg.norm(z)/denom,np.linalg.norm(z-v/scale@coef)/denom])
tab=pd.DataFrame(rows,columns=['subject','condition','trial','fixed','augmented'])
tab.to_csv(out/'motion_folds.csv',index=False)
q=tab.groupby(['subject','condition'])[['fixed','augmented']].mean().unstack()
complete=q.dropna()
assert len(complete)==44
d=complete.augmented-complete.fixed
idx=np.random.default_rng(22188).integers(0,len(d),(5000,len(d)))
outcomes=[]
for name in ['C00','C10','C01','C11','all']:
 x=d.mean(axis=1) if name=='all' else d[name]
 y=complete.fixed.mean(axis=1) if name=='all' else complete.fixed[name]
 outcomes.append([name,len(x),y.mean(),(x+y).mean(),x.mean(),*np.quantile(x.values[idx].mean(axis=1),[.025,.975]),(x<0).sum(),np.median(x)])
summary=pd.DataFrame(outcomes,columns='condition n base augmented difference lo hi improved medianDiff'.split())
summary.to_csv(out/'motion_compare.csv',index=False)
print(summary.to_string(index=False))
cal=pd.DataFrame(calib,columns=['subject','condition','trial','link','motion'])
cal.to_csv(out/'refit_folds.csv',index=False)
z=cal.groupby(['subject','condition'])[['link','motion']].mean().unstack().dropna()
assert z.index.equals(complete.index)
r=(z.motion-z.link).mean(axis=1)
print('refitted base and additional',z.link.values.mean(),z.motion.values.mean(),r.mean(),np.quantile(r.to_numpy()[idx].mean(axis=1),[.025,.975]),(r<0).sum())
for band,items in [('full',dst),('low',narrow)]:
 db={(i,c):[u,v,(u+v)/2] for i,c,u,v in items}
 ans=[]
 for a,key in enumerate(['COP','COG','joint']):
  M0,M1=library(6)[1],library(7)[1]
  A=np.vstack([db[i,'C00'][a] for i in complete.index])
  B=np.vstack([db[i,'C11'][a] for i in complete.index])
  lo,hi=profile(A,B,M0,M1,eps)
  for i,l,h,u,v in zip(complete.index,lo,hi,A.min(1),B.min(1)):
   ans.append([key,i,l,h,h-l,int(l<=0<=h),u,v])
 d=pd.DataFrame(ans,columns='channel subject low high width unresolved loss0 loss1'.split())
 d.to_csv(out/('channel_'+band+'.csv'),index=False)
 print(d.groupby('channel').agg({'width':'median','unresolved':'sum','loss0':'median','loss1':'median'}))
