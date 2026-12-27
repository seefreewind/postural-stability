import pandas as pd,numpy as np,hashlib,json,re,zipfile
from pathlib import Path
R=Path('raw'); O=Path('results')
z=zipfile.ZipFile(R/'hbedb.zip')
pref=z.namelist()[0].split('/')[0]+'/'
read=lambda n:z.read(pref+n)
sums={v:k for k,v in (x.split() for x in read('SHA256SUMS.txt').decode().splitlines())}
for n,h in sums.items():
 assert hashlib.sha256(read(n)).hexdigest()==h,n
print('verified SHA256',len(sums))
h=pd.read_excel(R/'BDSinfo.xlsx')
p=pd.read_csv(R/'PDSinfo.txt',sep='\t',encoding='latin1')
assert set(h.Trial)=={x[:-4] for x in sums if x.endswith('.dat')}
files={x['name']:x for x in json.load(open(R/'pds.json'))['files']}
assert hashlib.md5((R/'PDSinfo.txt').read_bytes()).hexdigest()==files['PDSinfo.txt']['computed_md5']
for row in h.itertuples():
 head=read(row.Trial+'.hea').decode()
 assert int(re.search(r'#Subject: *(\d+)',head)[1])==row.Subject
 assert head.splitlines()[0].split()[1:]==['8','100','6000']
 assert head.splitlines()[7].endswith('COPx') and head.splitlines()[8].endswith('COPy')
for row in p.itertuples():
 assert row.Trial[5:7]==row.Vision[0]+row.Surface[0]
 for e in ['grf','mkr','ang']:assert row.Trial+e+'.txt' in files
h.Height/=100
p=p.rename(columns={'Mass':'Weight'})
for cohort,t in [('H',h),('P',p)]:
 t['C']='C'+(t.Vision=='Closed').astype(int).astype(str)+(t.Surface=='Foam').astype(int).astype(str)
 assert t.Trial.is_unique
 a=t.groupby(['Subject','C']).size().unstack(fill_value=0)
 print(cohort,t.Subject.nunique(),len(t),a.sum(),a.min(axis=1).value_counts(),t.drop_duplicates('Subject').Age.describe())
 print(a[a.min(axis=1)<3])
 t[['Trial','Subject','C','Age','Height','Weight','Gender']].to_csv(O/(cohort+'meta.csv'),index=False)
 a.to_csv(O/(cohort+'counts.csv'))
 print(t.Date.min(),t.Date.max())
# No record linkage or identity inference. Only aggregate sample properties.
