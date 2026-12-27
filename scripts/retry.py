import json,hashlib,subprocess,time,sys
from pathlib import Path
files={x['name']:x for x in json.load(open('raw/pds.json'))['files']}
for n in set(line.split()[1] for line in Path('logs/pds.log').read_text().splitlines() if line.startswith('failed ')):
 x=files[n]; p=Path('raw')/('sealed' if n[5:7]=='CF' else 'inputs')/n
 if p.exists():continue
 q=p.with_suffix('.retry')
 for u in ['https://api.figshare.com/v2/file/download/'+str(x['id']),x['download_url']+'?download=1','https://figshare.com/ndownloader/files/'+str(x['id'])+'?download=1',x['download_url']]:
  print(n,u,flush=True)
  if subprocess.call(['curl','-fsSL','--max-time','100','-o',str(q),u])==0 and hashlib.md5(q.read_bytes()).hexdigest()==(x['computed_md5'] or x['supplied_md5']):
   q.replace(p);print('OK',n,flush=True);break
