"""Audit the fixed estimates retained from V4. Run with ./run V5/numeric/check.py from project root.
The reported column transcribes each estimate at manuscript precision. Sources are independent
recomputations from archived records where possible, otherwise comparisons to V3 output tables.
"""
from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import linregress
dest=Path(__file__).resolve().parent
root=dest.parents[1]
def t(n,base='V3/results'):return pd.read_csv(root/base/(n+'.csv'))
def raw(n):return t(n,'results')
rows=[]
def ck(label,real,expected):
 actual=np.atleast_1d(real).flatten()
 expected=expected.split()
 assert len(actual)==len(expected),(label,actual,expected)
 for j,(value,reference) in enumerate(zip(actual,expected),1):
  op=reference[0] if reference[0] in '<>' else '='
  v=reference.lstrip('<>')
  precision=len(v.split('e')[0].split('.')[-1]) if '.' in v else 0
  delta=10.**(int(v.split('e')[1]) if 'e' in v else 0)
  ok=(value<float(v) if op=='<' else value>float(v) if op=='>' else abs(value-float(v))<=.5*10**(-precision)*delta+1e-14)
  rows.append([label,j,value,reference,ok])
  if not ok:print(label,j,value,reference)
def pair(v,c):return np.r_[np.mean(v),np.quantile(np.asarray(v)[c].mean(1),[.025,.975])]
r=t('roots')
ck('roots count max error residual winding', [len(r),r.error.max(),r.residual.max(),r.right.max(),r.left.min()],'813 6.43e-13 2.59e-12 0 >0')
ck('grid counts',r.query('tau==.14 and M>=.10').groupby('a').size().loc[[6,7]],'399 402')
o=t('opposite').set_index('gap')
p=o.loc[.5]
ck('Figure 1', [p.M0,p.ML,p.MH,p.ML-p.M0,p.MH-p.M0], '1.497 0.978 2.151 -0.519 0.654')
ck('Figure 2',o.refined.loc[[.25,.5,1]],'.1181 .2441 .9254')
ck('prescribed gains',t('tangent').query('gap==.5').iloc[0][['k1','d1','k2','d2','slow','fast','L']], '9.778865 4.221151 9.113600 3.120810 .997 1.997 .1630')
ck('enclosure',t('enclosure').query('gap==.5').iloc[0][['lower','upper']],'>.16302 <.16339')
a=t('search').query('gap==.5')
ck('search',[len(a),a.converged.sum(),a.L.min()],'3 0 .1650')
b=t('double').set_index('gap')
ck('double root',[b.L[.5],b.scaledL[.001],b.L[.02],b.L[.01]],'.2222 1.5299 .000592 .000151')
ck('oracle %',100*t('finite_oracle').set_index('L').loc[[.2,.15]].values,'46.6 47.2 18.3 23.8')
ck('calibration',t('formal_epsilon').epsilon.iloc[0],'.01216')
sim=t('formal_sim')
s=sim.query("seconds==60 and repeats==3 and subgroup=='all'").set_index('scenario')
for scenario,expected in zip('gain feedback stiff scale colour delay combined floor'.split(),['99.1 39.2 1.23','99.5 42.0 1.23','99.1 95.7 1.78','99.2 99.2 1.11','81.3 81.3 1.14','64.9 24.6 1.16','70.0 32.0 1.07','76.0 76.0 1.23']):
 x=s.loc[scenario]
 ck('Table 1 '+scenario,[100*x.coverage,100*x.unknown,x.medianWidth],expected)
a=sim.query("scenario=='gain' and subgroup=='large'").set_index(['seconds','repeats'])
x=a.loc[(60,3)]
ck('gain simulation', [x.n,x.correct*x.n,x.unknown*x.n,x.correct*100,x.correct_lo*100,x.correct_hi*100,a.correct[60,1]*100,a.correct[30,3]*100], '664 528 136 79.5 76.3 82.4 46.1 55.0')
ck('simulation controls', [s.decline.scale*1000,s.decline.colour*1000,s.decline_lo.colour*100,s.decline_hi.colour*100,s.increase.colour*1000,s.unknown.equal*1000,s.coverage.equal*1000,s.decline.time*1000,s.unknown.switch*100],'2 135 11.5 15.8 52 998 964 4 44.1')
for idx,c in enumerate('HP'):
 def check(label,v,h,p):ck(c+' '+label,v,[h,p][idx])
 d=pd.concat([raw(c+k) for k in ['inputs','sealed']])
 meta=raw(c+'meta').drop_duplicates('Subject').set_index('Subject')
 z=np.log(d.AP).groupby([d.Subject,d.C]).mean().unstack().apply(np.exp)
 obs=z.dropna()
 q=t(c+'mt_paired')
 y=q.dropna(subset=['Y11'])
 assert np.allclose(obs.loc[y.Subject,['C00','C10','C01','C11']].values,y[['Y00','Y10','Y01','Y11']].values)
 assert np.allclose(y.Y10*y.Y01/y.Y00,y.M2) and np.allclose(y.Y10+y.Y01-y.Y00,y.M1)
 assert np.allclose(y.M6,raw(c+'mt_pred').set_index('Subject').loc[y.Subject].M6)
 assert np.allclose(y.d,abs(np.log(y.M6/y.Y11))-abs(np.log(y.M2/y.Y11)))
 assert (y.n==3).all() and (y.M1>0).all()
 assert d.valid.all()
 check('subjects + trials',[len(meta),len(d),len(q),len(obs)],'163 1930 160 158','49 588 49 49')
 check('Age sex',[y.Age.mean(),y.Age.std(),(y.Gender=='F').sum()],'47.5 22.9 114','45.9 20.6 23')
 check('COP reconstruction maximum',d.check.abs().max(),'<.001','<.019')
 if c=='H':
  ck('missing triples',[len(meta)*3-(d.C==v).sum() for v in ['C00','C10','C01','C11']],'0 2 9 15')
  ck('missing cases',[z.C11.isna().sum(),meta.loc[z.C11.isna()].Age.mean(),z.C00[z.C11.isna()].mean(),obs.C00.mean()],'5 65.2 7.32 4.60')
 ic=[]
 for k in ['C00','C10','C01','C11']:
  a=d[d.C==k].groupby('Subject').AP.apply(lambda x:np.log(x.values))
  v=np.stack(a[a.apply(len)==3])
  ssb=3*v.mean(1).var(ddof=1);ssw=v.var(1,ddof=1).mean()
  ic.extend([*obs[k].quantile([.50,.25,.75]),(ssb-ssw)/(ssb+2*ssw),len(v)])
 check('Table 2 median Q1 Q3 ICC n',ic,'4.23 3.38 5.16 .71 163 4.64 3.58 5.69 .64 162 10.19 8.41 11.96 .69 160 11.05 9.23 12.83 .76 158','4.53 3.66 5.68 .58 49 4.75 4.17 5.75 .46 49 8.75 7.86 11.46 .71 49 9.87 8.93 11.60 .81 49')
 def bootstrap(n):return np.random.default_rng(82711+idx).integers(n,size=(5000,n))
 ix=bootstrap(len(y))
 vals=[]
 for mode,success in [('mt',False),('mt',True),('mt50',False),('welch',False)]:
  p=raw(c+mode+'_paired').dropna(subset=['Y11'])
  if success:p=p[p.reason=='ok']
  err=abs(np.log(p.M6/p.Y11))-abs(np.log(p.M2/p.Y11))
  vals.extend([len(p),*pair(err,bootstrap(len(p)))])
 check('Table 3 n delta LL UL',vals,'158 -.0040 -.0116 .0035 141 -.0045 -.0133 .0039 158 -.0072 -.0156 .0014 158 -.0035 -.0105 .0034','49 -.0041 -.0130 .0042 45 -.0045 -.0143 .0045 49 -.0100 -.0226 .0015 49 -.0074 -.0206 .0043')
 for i,m in enumerate(['M1','M2','M6']):
  x=y[m]
  check(m+' MALE MAE bias',[abs(np.log(x/y.Y11)).mean(),abs(x-y.Y11).mean(),np.log(x/y.Y11).mean()],['.1524 1.65 -.0643','.2122 2.41 -.0245','.2082 2.40 -.0108'][i],['.1561 1.54 -.1007','.1918 1.93 -.0772','.1877 1.92 -.0637'][i])
 check('fallback and calibration',[(y.reason!='ok').sum(),(y.reason!='ok').mean()*100,*[linregress(np.log(y[m]),np.log(y.Y11)).slope for m in ['M2','M6']]],'17 10.8 .393 .405','4 8.2 .530 .532')
 if c=='H':
  ck('wins ties losses separation',[(y.d<-1e-10).sum(),(abs(y.d)<=1e-10).sum(),(y.d>1e-10).sum(),abs(np.log(y.M6/y.M2)).median()],'64 34 60 .0123')
  a=q[q.Y11.isna()];ck('missing bound',(y.d.sum()+np.array([-1,1])*abs(np.log(a.M6/a.M2)).sum())/len(q),'>-.00414 <-.00375')
 ratios=[]
 for key in ['AP','ML']:
  e=np.log(d[key]).groupby([d.Subject,d.C]).mean().unstack().loc[y.Subject]
  ratios.extend(np.exp(pair(e.C11+e.C00-e.C10-e.C01,ix)))
 check('AP ML ratio and age',[*ratios,linregress(y.Age/10,y.interaction).slope],'1.025 .980 1.070 1.131 1.087 1.174 .0225','1.080 1.010 1.152 1.152 1.060 1.251 -.0011')
 x=raw(c+'profile').set_index('scenario')
 check('boundary and ambiguity',[(y.K00.isin([8,20])|y.D00.isin([2,6])).sum(),x.unresolved.default,x.changed.earlier,x.width.default,x.width.redder],'76 101 61 1.64 2.22','30 39 17 1.42 2.27')
 x=t('contrasts').query('dataset==@c').set_index('metric')
 check('addition and omission',[*x.loc['add-feedback',['mean','low','high']],x['mean']['all_addSD'],x['mean']['all_prodSD'],*x.loc['all_SDdiff',['mean','low','high']],x['mean']['base_SDdiff']],'-.0557 -.0732 -.0388 .0845 .1352 -.0507 -.0568 -.0445 -.0388','-.0316 -.0598 -.0046 .0940 .1400 -.0459 -.0583 -.0337 -.0325')
 x=t('carry').query('db==@c')
 check('carry',[*x.iloc[0][['mae','delta','lo','hi']],x.mae.iloc[1]],'.1338 .0187 .0023 .0354 .8761','.1782 -.0221 -.0600 .0164 .7668')
 x=t('continuous').query('dataset==@c and condition=="C00"')
 check('refine and continuous',[t(c+'_grid4').unresolved.sum(),*x.groupby('wider').edge.sum(),*t('continuous_pred').query('db==@c').groupby('wide').error.mean()],'115 61 0 .2085 .2138','42 26 0 .1873 .1838')
 a=t('shared').query('db==@c and upper==4')
 x=a.query('multiplier==1 and step==.1')
 check('shared spectra',[*x.shared.quantile([.50,.25,.75]),a.query('step==.1 and multiplier==2').shared.median(),a.query('step==.2 and multiplier==1').shared.median(),x.premium.mean(),(x.premium<1e-9).sum(),x.challenge_extra.median(),(x.joint_only>1e-9).sum(),(x.joint_cost>1e-9).sum()],'1.232 .979 1.497 .680 .830 .041 108 .0714 9 4','1.169 .900 1.607 .633 .873 .022 37 .0715 7 1')
x=raw('nested')
ck('nested',[abs(x[k]-x.logObserved).mean() for k in ['mean','ridge','extended']],'.1818 .1017 .1021')
for j in [1,2,4]:
 a=t('likelihood'+str(j));ck('likelihood '+str(j),[a.true.between(a.lo,a.hi).mean()*100,(a.hi-a.lo).median()],{1:'85.4 .758',2:'94.4 .876',4:'95.6 .918'}[j])
 if j!=2:
  x=t('offgrid_grid'+str(j));ck('offgrid '+str(j),[x.large.sum(),x[x.large].correct.mean()*100,x.width.median()],{1:'666 80.9 1.28',4:'666 78.5 1.41'}[j])
k=raw('kinematics')
f=k[k.status=='ok'];o=f[~((f.subject.isin(set(f.subject)-set(t('kin_clean').query("condition in ['C01','C11']").subject)))&f.condition.isin(['C01','C11']))]
order=['C00','C10','C01','C11']
ck('motion counts',[len(k),len(k)-len(f),len(o),*o.groupby('condition').size().loc[order]],'588 14 568 144 145 138 141')
for i,g in enumerate([f,o,o[o.subject.isin(o.groupby('subject').size().loc[lambda a:a==12].index)]]):
 a=g.groupby(['subject','condition']).NRMSE.mean().unstack()
 ck('NRMSE '+str(i),a.median()[order],'.147 .123 .086 .078' if i==2 else '.147 .125 .088 .078')
for i,band in enumerate(['full','low']):
 g=t('clean_'+band).groupby('channel')
 ck(band+' channels',[*g.unresolved.sum()[['COP','COG','joint']],*g.loss0.median()[['COP','COG']]],'35 22 30 .40 3.35' if i==0 else '21 17 17 .23 .20')
a=t('motion_audit')
ck('motion 43',a.iloc[1,1:].values,'43 .1100 .1051 -.00494 -.00650 -.00355 39')
ck('refitted 43',a.iloc[3,4:].values,'-.00320 -.00426 -.00222 36')
ck('motion 44',a.delta.iloc[[0,2]],'-.00521 -.00342')
df=pd.DataFrame(rows,columns=['measure','position','recomputed_or_archived','target','matches'])
df.to_csv(dest/'checks.csv',index=False)
print(df.matches.value_counts())
assert df.matches.all(), 'Consult checks.csv for differences.'
