from double import *
def enclose(p,q,n=200000):
 # On each cell bound |D'|, |D''| and |D| using centre values and triangle inequality.
 step=2*np.pi*(5-.05)/n
 omega=2*np.pi*.05+step*(np.arange(n)+.5);z=1j*omega;w=omega+step/2
 second=np.zeros(n)
 for a in (p,q):
  k,d,_,t=a
  dd=2+2*t*d+t*t*(k+w*d)
  first=abs(derivative(z,a)*D(z,a))+dd*step/2
  denom=abs(D(z,a))-first*step/2
  assert min(denom)>0
  second+=dd/denom+(first/denom)**2
 g=abs((derivative(z,p)-derivative(z,q)).imag)
 return max(g),max(g+second*step/2)
rows=[]
for t in pd.read_csv(out/'tangent.csv').itertuples():
 p=[t.k1,t.d1,7,.14];q=[t.k2,t.d2,7,.14]
 lo,hi=enclose(p,q)
 assert lo-1e-10<=t.L<=hi+1e-10
 rows.append([t.gap,lo,hi])
print(rows);pd.DataFrame(rows,columns=['gap','lower','upper']).to_csv(out/'enclosure.csv',index=False)
