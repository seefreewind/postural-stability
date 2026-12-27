"""Run at V3 with PYTHONPATH=$PWD/scripts ./run ../V5/graphics/figures.py [kin].
The optional kin argument draws Figures 6 and 7. All inputs are read-only."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from model import critical, G2, out
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
target=Path(__file__).resolve().parent/'figures'
target.mkdir(exist_ok=True)
ink='#142D40'
blue='#145888'
orange='#CE551D'
teal='#078078'
gray='#677888'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
 'axes.spines.right':False,'axes.edgecolor':'#8296A2','axes.linewidth':.65,
 'text.color':ink,'axes.labelcolor':ink,'axes.labelpad':5,'axes.axisbelow':True,
 'xtick.color':ink,'ytick.color':ink,'xtick.major.width':.6,'ytick.major.width':.6,
 'xtick.major.size':3,'ytick.major.size':3,'xtick.labelsize':8,'ytick.labelsize':8,
 'legend.frameon':False,'legend.fontsize':8,'legend.handlelength':2.2,'legend.handletextpad':.55,
 'axes.titleweight':'bold','axes.titlesize':10,'lines.linewidth':1.7,'lines.markersize':5,
 'svg.fonttype':'none','svg.hashsalt':'postural-stability-2026','hatch.linewidth':.65})
def start(n=2,h=3.2):
 fig,axes=plt.subplots(1,n,figsize=(7.5,h),layout='constrained')
 fig.get_layout_engine().set(w_pad=.07,h_pad=.08,wspace=.05)
 for ax in axes:
  ax.grid(axis='y',which='major',lw=.55,color='#DFE7EC')
 return (fig,*axes)
def title(ax,letter,txt):
 ax.set_title(letter+'   '+txt,loc='left',pad=10)
def save(fig,i):
 for ext in ['svg','png']:
  fig.savefig(target/f'Fig{i}.{ext}',dpi=600,facecolor='white',metadata={'Date':None} if ext=='svg' else None)
 plt.close(fig)
 print('Checked and exported',i)
def csv(name):
 return pd.read_csv(out/(name+'.csv'))
def baseline(ax,y,style='--'):
 ax.axhline(y,color=gray,ls=style,lw=1.15,zorder=1)
def data1():
 fig,a,b,c=start(3,2.8)
 f=np.linspace(.05,5,1000)
 row=csv('opposite').query('gap==.5').iloc[0]
 assert row.ML<row.M0-.5 and row.MH>row.M0+.5
 L,H=[G2(f,[row['kp'+k],row['kd'+k],row['a'+k],row['tau'+k]]) for k in ['L','H']]
 common=np.sqrt(L*H)
 for G,col,label,style in [(L,orange,'Slower','-'),(H,blue,'Faster',(0,(4,2)))]:
  a.plot(f,G/G.mean(),color=col,label=label,ls=style)
  q=common/G
  b.plot(f,q,color=col,ls=style)
  np.testing.assert_allclose(q*G,common,rtol=1e-14)
  c.plot(f,q*G/common.mean(),color=col,ls=style,lw=2.9 if col==orange else 1.65)
 for ax,letter,txt in zip([a,b,c],'ABC',['Equal mean power','Input spectra','Matched outputs']):
  title(ax,letter,txt)
  ax.set(xlabel='Frequency (Hz)',xticks=[0,1,2,3,4,5],xlim=(0,5.05))
 for ax in [a,c]: ax.set(ylabel='Relative power',ylim=(0,5.65),yticks=range(6))
 a.legend(loc='upper right')
 b.set(ylabel='Relative input power',ylim=(.48,1.87),yticks=[.5,.75,1,1.25,1.5,1.75])
 baseline(b,1,':')
 save(fig,1)
def data2():
 fig,a,b=start()
 k=np.linspace(8,20,160)
 for d,col,style in [(3.25,blue,'-'),(4,teal,'--'),(5,orange,'-.')]:
  a.plot(k,[critical([x,d,7,.14])*1000 for x in k],label=f'd = {d:g} s⁻¹',color=col,ls=style)
 baseline(a,140,':')
 a.text(8.25,150,'140 ms',size=8,color=gray)
 a.set(xlabel='Proportional gain (s⁻²)',ylabel='First critical delay (ms)',xlim=(8,20),ylim=(122,430),xticks=range(8,21,2))
 a.legend(loc='upper right')
 title(a,'A','Stability boundary')
 t=csv('opposite');u=csv('tangent').query('gap>=.1')
 np.testing.assert_allclose(t.gap,u.gap)
 assert np.isclose(t.refined[t.gap==.5].item(),.2441,atol=.00005)
 assert np.isclose(u.L[u.gap==.5].item(),.163026,atol=.000001)
 b.plot(t.gap,t.refined,'o-',color=blue,label='Original grid',mfc='white',mew=1.3)
 b.plot(u.gap,u.L,'s--',color=orange,label='Prescribed roots',ms=4)
 b.legend(loc='lower right')
 b.set(xlabel='Minimum rate change per direction (s⁻¹)',ylabel='Input log-slope bound (s)',yscale='log',xticks=t.gap)
 b.set_xticklabels(['0.1','0.25','0.5','0.75','1','1.25'])
 title(b,'B','Threshold for matching spectra')
 save(fig,2)
def data3():
 fig,a,b=start()
 t=csv('double')
 np.testing.assert_allclose(t.L/t.gap**2,t.scaledL)
 a.loglog(t.gap,t.L,'o-',ms=4.8,mfc='white',mew=1.3,color=teal,label='Shared derivative gain')
 a.loglog(t.gap,1.53260168439*t.gap**2,ls=':',color=ink,label='Local asymptote')
 a.set(xlabel='Rate change from baseline (s⁻¹)',ylabel='Required log-slope bound (s)')
 a.legend(loc='upper left')
 title(a,'A','Near a double root')
 t=csv('finite')
 for time,col,sty in [(30,ink,'-'),(60,teal,'--'),(240,orange,'-.')]:
  q=t[(t.duration==time)&(t.repeats==3)]
  np.testing.assert_allclose(q.riskLower,.5*(1-np.sqrt(-np.expm1(q.logAffinitySquared))),atol=1e-14)
  b.plot(q.L,100*q.riskLower,ls=sty,color=col,label=f'{time} s')
 oracle=csv('finite_oracle')
 assert np.isclose(oracle.query('L==.2').oracleError.item(),.472025)
 b.scatter(oracle.L,100*oracle.oracleError,color=teal,zorder=4,s=31,edgecolor='white',linewidth=.65,label='Oracle, 60 s')
 b.set(xlabel='Allowed log-slope bound (s)',ylabel='Direction error (%)',ylim=(-1,53),xlim=(0,.26))
 b.legend(loc='upper left')
 title(b,'B','Three records per condition')
 save(fig,3)
def data4():
 fig,a,b=start(h=3.2)
 t=csv('formal_sim')
 for rr,col,sty in [(1,ink,'o-'),(2,teal,'s-.'),(3,orange,'^-')]:
  q=t.query("scenario=='gain' and subgroup=='large' and repeats==@rr").sort_values('seconds')
  assert list(q.seconds)==[30,45,60] and q.n.eq(664).all()
  a.errorbar(q.seconds,100*q.correct,yerr=100*np.array([q.correct-q.correct_lo,q.correct_hi-q.correct]),fmt=sty,capsize=3,label=str(rr)+' trial'+('s' if rr>1 else ''),color=col,elinewidth=1.15)
 baseline(a,80)
 a.legend(loc='lower right')
 a.set(ylim=(0,100),xticks=[30,45,60],xlabel='Trial duration (s)',ylabel='Correct direction (%)',xlim=(28,62))
 title(a,'A','Recovery for |ΔM| ≥ 0.5 s⁻¹')
 q=t.query("subgroup=='all' and seconds==60 and repeats==3").set_index('scenario').loc[['unchanged','scale','colour','floor','time']]
 assert q.n.eq(1000).all() and q.at['colour','decline']==.135
 for j,(idx,v) in enumerate(q.iterrows()):
  b.errorbar(v.decline*100,j,xerr=[[100*(v.decline-v.decline_lo)],[100*(v.decline_hi-v.decline)]],fmt='D' if idx=='colour' else 'o',capsize=3,color=orange if idx=='colour' else blue)
  b.text(100*v.decline_hi+.5,j,f'{100*v.decline:.1f}',fontsize=8,va='center')
 b.axvline(10,ls='--',color=gray,lw=1.15)
 b.set(yticks=range(5),yticklabels=['Unchanged','Scale only','Colour only','Noise floor','Time solver'],xlabel='False decline (%)',ylim=(4.5,-.5),xlim=(-.5,20))
 title(b,'B','No change in stability')
 save(fig,4)
def data5():
 fig,a,b,c=start(3,2.90)
 for j,(key,name,ax) in enumerate([('H','HBEDB',a),('P','PDS',b)]):
  t=csv(key+'mt_paired').dropna(subset=['Y11'])
  w=t.reason=='ok'
  assert len(t)==[158,49][j] and (~w).sum()==[17,4][j]
  assert max(t.Y11.max(),t.M6.max(),t.M2.max())<28
  ax.plot([0,28],[0,28],ls=':',color=gray,lw=1.15)
  ax.scatter(t.M2,t.Y11,s=24,facecolor='none',edgecolor=blue,lw=.8,label='Product')
  ax.scatter(t.M6[w],t.Y11[w],s=7,c=orange,label='Feedback')
  ax.scatter(t.M6[~w],t.Y11[~w],s=13,c=ink,marker='x',lw=.9,label='Fallback')
  ax.set(xlabel='Predicted RMS (mm)',xlim=(0,28),ylim=(0,28),xticks=range(0,26,5),yticks=range(0,26,5))
  title(ax,'AB'[j],name+f'  (n = {len(t)})')
  e=csv(key+'evaluation').iloc[0]
  np.testing.assert_allclose(t.d,np.abs(np.log(t.M6/t.Y11))-np.abs(np.log(t.M2/t.Y11)),atol=1e-13)
  assert np.isclose(t.d.mean(),e.delta)
  c.scatter(t.d,j+np.random.default_rng(4+j).uniform(-.15,.15,len(t)),s=7,color=gray,alpha=.6,lw=0)
  c.errorbar(e.delta,j+.24,xerr=[[e.delta-e.lower],[e.upper-e.delta]],color=orange,fmt='o',capsize=3,ms=4)
  c.text(0,j+.48,f'{e.delta:.4f} [{e.lower:.4f}, {e.upper:.4f}]'.replace('-','−'),ha='center',va='center',size=7.15,bbox=dict(fc='white',ec='none',pad=0.2))
 a.set_ylabel('Observed RMS (mm)')
 b.legend(loc='upper left',fontsize=7.3,handletextpad=.05,borderaxespad=.1,handlelength=1.4)
 c.axvline(0,color=ink,ls=':',lw=1)
 c.set(yticks=[0,1],yticklabels=['H','P'],ylim=(1.7,-.3),xlim=(-.25,.25),xticks=[-.2,0,.2],xlabel='Paired loss difference')
 title(c,'C','Feedback − product')
 save(fig,5)
def data6():
 t=csv('shared')
 fig,a,b=start(h=3.2)
 for i,(db,name,col,marker) in enumerate([('H','HBEDB',blue,'o'),('P','PDS',orange,'s')]):
  r=t[(t.db==db)&(t.upper==4)&(t.step==.1)]
  for j in range(3):
   v=r[r.multiplier==j].shared.quantile([.25,.5,.75]).to_numpy()
   a.errorbar(j+(i-.5)*.17,v[1],yerr=[[v[1]-v[0]],[v[2]-v[1]]],fmt=marker,color=col,label=name if j==0 else None,capsize=4)
  sample=r[r.multiplier==1]
  for j,key in enumerate(['joint_only','joint_cost']):
   count=int((sample[key]>1e-9).sum())
   assert count==[[9,4],[7,1]][i][j] and len(sample)==[158,49][i]
   bar=b.bar(j+(i-.5)*.34,100*count/len(sample),width=.315,color=col,hatch='///' if i else None,edgecolor='white',linewidth=.4)
   b.bar_label(bar,labels=[f'{count}/{len(sample)}'],padding=3,fontsize=8)
 a.set(xticks=[0,1,2],xticklabels=['Midpoint','Trial range','Double range'],ylabel='Shared slope requirement (s)',ylim=(0,3.9))
 a.legend(loc='upper right')
 title(a,'A','Spectral envelopes')
 b.set(xticks=[0,1],xticklabels=['Challenge alone','With baseline'],ylabel='Records with increased slope (%)',ylim=(0,18),yticks=[0,4,8,12,16])
 title(b,'B','Effect of requiring shared values')
 save(fig,6)
def data7():
 t=csv('kin_clean')
 fig,a,b=start(h=3.5)
 for i,(key,lab,col,marker) in enumerate(zip(['C00','C10','C01','C11'],['Open, firm','Closed, firm','Open, foam','Closed, foam'],[ink,blue,teal,orange],'os^D')):
  g=t[t.condition==key]
  assert len(g)==[49,49,48,48][i] and g.subject.is_unique
  for j,band in enumerate(['Low','High']):
   d=g['gain'+band]/g['pred'+band]
   v=d.quantile([.25,.5,.75]).values
   a.errorbar(j+(i-1.5)*.14,v[1],yerr=[[v[1]-v[0]],[v[2]-v[1]]],fmt=marker,color=col,capsize=3,label=lab if j==0 else None)
  b.scatter(i+np.random.default_rng(i).uniform(-.19,.19,len(g)),g.NRMSE,color=col,marker=marker,s=12,alpha=.62,lw=0)
  b.plot([i-.27,i+.27],[g.NRMSE.median()]*2,color=ink,lw=1.9)
 a.set(xticks=[0,1],xticklabels=['0.1–0.5','0.5–1.0'],ylabel='Observed / predicted gain',xlabel='Frequency (Hz)',xlim=(-.44,1.44))
 baseline(a,1,':')
 fig.legend(*a.get_legend_handles_labels(),ncol=4,loc='outside lower center',fontsize=8)
 title(a,'A','Motion-to-pressure gain')
 b.set_yscale('log')
 b.set_yticks([.05,.075,.1,.15,.2,.3])
 b.yaxis.set_major_formatter(FuncFormatter(lambda y,_:f'{y:g}'))
 b.minorticks_off()
 b.set(xticks=range(4),xticklabels=['C00','C10','C01','C11'],xlabel='Condition',ylabel='Normalised spectral error')
 title(b,'B','Error across 0.1–1.0 Hz')
 save(fig,7)
if __name__=='__main__':
 for task in ([data6,data7] if 'kin' in sys.argv else [data1,data2,data3,data4,data5]):
  task()
