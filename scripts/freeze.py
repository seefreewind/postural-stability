from pathlib import Path
import hashlib,json,datetime
O=Path('results');lock=O/'prediction.lock'
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify():
 data=json.loads(lock.read_text())
 for p,h in data['sha256'].items():
  if digest(p)!=h:raise RuntimeError('frozen input changed '+p)
if __name__=='__main__':
 paths=['results/formal_sim.csv','results/roots.csv']+['scripts/'+x+'.py' for x in ('predict','model','features','dynamics','evaluate','freeze')]
 for cohort in 'HP':
  paths+=['results/'+cohort+x for x in ('meta.csv','inputs.csv','inputs.npz','mt_pred.csv','mt50_pred.csv','welch_pred.csv')]
 if not lock.exists():
  assert not list(O.glob('?sealed.csv'))
  with lock.open('x') as f:json.dump(dict(time=datetime.datetime.now().astimezone().isoformat(),sha256={p:digest(p) for p in paths}),f,indent=2)
 verify()
