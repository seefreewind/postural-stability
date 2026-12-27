import json,hashlib,subprocess,concurrent.futures as cf,time,sys
from pathlib import Path
f=json.load(open('raw/pds.json'))['files']
def fetch(x):
 n=x['name']; p=Path('raw')/('sealed' if n[5:7]=='CF' else 'inputs')/n
 p.parent.mkdir(exist_ok=True)
 def good(q):return q.exists() and q.stat().st_size==x['size'] and hashlib.md5(q.read_bytes()).hexdigest()==(x['computed_md5'] or x['supplied_md5'])
 if good(p):return
 q=p.with_suffix('.part')
 for i in range(5):
  u=x['download_url'] if i%2==0 else 'https://figshare.com/ndownloader/files/'+str(x['id'])
  if subprocess.call(['curl','-fsL','--max-time','160','-o',str(q),u])==0 and good(q):
   q.replace(p);return
  time.sleep(2**i)
 print('failed',n,flush=True)
with cf.ThreadPoolExecutor(6) as pool:
 for ext in ('grf','mkr'):
  files=sorted([x for x in f if x['name'].endswith(ext+'.txt') and len(x['name'])==15],key=lambda x:x['name'][5:7]=='CF')
  print(ext,len(files),flush=True)
  for i,_ in enumerate(pool.map(fetch,files)):
   if i%50==0: print(time.ctime(),i,flush=True)
