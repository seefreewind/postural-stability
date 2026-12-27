from pathlib import Path
import pandas as pd,numpy as np,sys,hashlib,json,time,io
from freeze import verify
from scipy.signal import detrend,windows
verify()
files={x['name']:x for x in json.load(open('raw/pds.json'))['files']}
def read(name,cols,folder):
 path=Path('raw')/folder/name
 raw=path.read_bytes()
 assert hashlib.md5(raw).hexdigest()==(files[name]['computed_md5'] or files[name]['supplied_md5'])
 return pd.read_csv(io.BytesIO(raw),sep='\t',usecols=cols)
def calc(r):
 folder='sealed' if r.C=='C11' else 'inputs'
 d=read(r.Trial+'mkr.txt',['Time','COG_X','COG_Y'],folder)
 g=read(r.Trial+'grf.txt',['Time','COPNET_X'],folder)
 assert len(g)==len(d)==6000 and np.allclose(g.Time,d.Time)
 x=d.COG_X.to_numpy();y=g.COPNET_X.to_numpy()
 if not np.isfinite(x+y).all():return [r.Trial,r.Subject,r.C,'nonfinite']+[np.nan]*7
 # Smooth taper before frequency weighting to reduce leakage
 f=np.fft.rfftfreq(len(x),.01)
 X,Y=np.fft.rfft(detrend(np.array([x,y]),axis=1)*windows.hann(len(x)))
 H=1+1.15*.55*r.Height*(2*np.pi*f)**2/9.81
 pred=H*X
 vals=[]
 for a,b in [(.1,.5),(.5,1.)]:
  ix=(f>=a)&(f<b)
  vals.extend([np.linalg.norm(Y[ix])/np.linalg.norm(X[ix]),np.linalg.norm(pred[ix])/np.linalg.norm(X[ix]),np.angle(np.vdot(X[ix],Y[ix]),deg=True)])
 ix=(f>=.1)&(f<1)
 return [r.Trial,r.Subject,r.C,'ok',*vals,np.linalg.norm((Y-pred)[ix])/np.linalg.norm(Y[ix])]
df=pd.read_csv('results/Pmeta.csv')
records=[];pending=list(df.itertuples());last=time.time()
if '--resume' in sys.argv:
 records=pd.read_csv('results/kinematics.csv').values.tolist()
 done={row[0] for row in records}
 pending=[r for r in pending if r.Trial not in done]
while pending:
 still=[]
 for r in pending:
  path=Path('raw')/('sealed' if r.C=='C11' else 'inputs')/(r.Trial+'mkr.txt')
  if not path.is_file():still.append(r);continue
  records.append(calc(r));last=time.time()
 if len(still)<len(pending):
  result=pd.DataFrame(records,columns='trial subject condition status gainLow predLow angleLow gainHigh predHigh angleHigh NRMSE'.split())
  result.to_csv('results/kinematics.csv',index=False)
  print(len(result),time.ctime(),flush=True)
 if time.time()-last>600:raise RuntimeError(str([r.Trial for r in still]))
 pending=still
 if pending:time.sleep(15)
subject=result.groupby(['condition','subject']).mean(numeric_only=True)
subject.to_csv('results/kin_subject.csv')
print(result.status.value_counts(),subject.groupby(level=0).median().to_string())
print(subject.groupby(level=0).NRMSE.quantile([.25,.75]))
