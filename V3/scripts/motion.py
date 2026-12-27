from model import *
import json,hashlib,io
from scipy.signal import windows,detrend
from concurrent.futures import ThreadPoolExecutor
raw=Path('../raw')
files={x['name']:x for x in json.load(open(raw/'pds.json'))['files']}
meta=pd.read_csv('../results/Pmeta.csv')
def process(r):
 root=raw/('sealed' if r.C=='C11' else 'inputs')
 def read(ext,cols):
  n=r.Trial+ext+'.txt'
  b=(root/n).read_bytes()
  assert hashlib.md5(b).hexdigest()==(files[n]['computed_md5'] or files[n]['supplied_md5'])
  u=pd.read_csv(io.BytesIO(b),sep='\t',usecols=['Time']+cols)
  assert len(u)==6000 and np.allclose(u.Time,np.arange(6000)/100)
  return u
 names=['Shoulder','GTR','Knee','Ankle']
 m=read('mkr',['COG_X']+[side+'.'+n+'_'+axis for side in 'RL' for n in names for axis in 'XY'])
 y=read('grf',['COPNET_X']).COPNET_X.values
 def pos(n):
  return np.array([(m['R.'+n+'_'+axis]+m['L.'+n+'_'+axis]).values/2 for axis in 'XY'])
 def angle(n1,n2):
  x,y=pos(n1)-pos(n2)
  return np.arctan2(x,y)
 thigh=angle('GTR','Knee')
 hip=angle('Shoulder','GTR')-thigh
 knee=thigh-angle('Knee','Ankle')
 z=np.array([y,m.COG_X.values,hip,knee])
 finite=np.isfinite(z).all(1)
 z[~finite]=0
 F=np.fft.rfft(detrend(z)*windows.hann(6000))[:,:241]
 S=mt(z);F[~finite]=np.nan;S[~finite]=np.nan
 return F,S
if __name__=='__main__':
 with ThreadPoolExecutor(3) as pool:
  rows=list(pool.map(process,meta.itertuples()))
 F,S=map(np.array,zip(*rows))
 np.savez_compressed(out/'motion.npz',F=F,S=S)
 print('finite trial counts',np.isfinite(F[:,:,0]).sum(0))
