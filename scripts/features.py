import numpy as np,pandas as pd,zipfile,re,sys,json,hashlib
from pathlib import Path
from scipy.signal import windows,welch
from functools import lru_cache
R=Path('raw');O=Path('results')
@lru_cache(None)
def taper(n):return windows.dpss(n,2,3)
def mt(x):
 x=x-x.mean(-1,keepdims=True)
 return (abs(np.fft.rfft(x[...,None,:]*taper(x.shape[-1]),axis=-1)[...,:x.shape[-1]//25+1])**2).mean(-2)*.02
def loadH(row,z):
 read=lambda ext:z.read('human-balance-evaluation-database-1.0.0/'+row.Trial+'.'+ext)
 header=read('hea').decode().splitlines()
 raw=np.frombuffer(read('dat'),'<i4').reshape(-1,8)
 def channel(j):
  gain,zero=re.match(r'([^()]+)\(([^)]+)\)',header[j+1].split()[2]).groups()
  return (raw[:,j].astype(float)-float(zero))/float(gain)
 a,b=10*channel(6),10*channel(7)
 check=np.max(abs(a+1000*channel(4)/channel(2)))
 return a,b,check,int((raw[:,6:]==-2147483648).sum())
def loadP(row,folder):
 p=R/folder/(row.Trial+'grf.txt')
 d=pd.read_csv(p,sep='\t')
 assert np.allclose(d.Time,np.arange(len(d))/100,atol=1e-6)
 calc=(d.RCOP_X*d.RGRF_Y+d.LCOP_X*d.LGRF_Y)/d.GRFNET_Y
 return d.COPNET_X.values*1000,d.COPNET_Z.values*1000,1000*np.max(abs(calc-d.COPNET_X)),0
def stats(x):
 c=x-x.mean()
 return c.std(),abs(np.diff(c)).max(),np.max(abs(c)),np.mean(abs(np.diff(c)))*100
def process(cohort,part):
 assert part in ('inputs','sealed')
 if part=='sealed':
  from freeze import verify
  verify()
 t=pd.read_csv(O/(cohort+'meta.csv'))
 z=zipfile.ZipFile(R/'hbedb.zip') if cohort=='H' else None
 rows=[];spectra=[];spec50=[];wel=[]
 for r in t[(t.C=='C11')==(part=='sealed')].itertuples():
  a,b,check,missing=loadH(r,z) if z else loadP(r,part)
  assert len(a)==6000 and np.isfinite(a).all() and np.isfinite(b).all(),r.Trial
  rms,jump,peak,velocity=stats(a)
  valid=(rms>0 and b.std()>0 and missing==0 and np.mean(np.diff(a)==0)<.95)
  rows.append([r.Trial,r.Subject,r.C,rms,a[500:-500].std(),b.std(),velocity,jump,peak,check,missing,valid])
  spectra.append(mt(a));spec50.append(mt(a[500:-500]))
  wel.append(welch(a,fs=100,nperseg=2000,noverlap=1000,nfft=6000)[1][:241])
 df=pd.DataFrame(rows,columns='Trial Subject C AP AP50 ML velocity jump peak check missing valid'.split())
 print(df.groupby('C').agg({'valid':'sum','AP':'median','check':'max','missing':'sum','jump':'max'}))
 print(df.loc[~df.valid].head())
 df.to_csv(O/(cohort+part+'.csv'),index=False)
 np.savez(O/(cohort+part+'.npz'),mt=spectra,mt50=spec50,welch=wel)
if __name__=='__main__':process(*sys.argv[1:])
