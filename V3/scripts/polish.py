from double import *
from scipy.optimize import minimize
# Search restricted to exact prescribed real roots, fast branch at a double root
m=-collocate([13,3.5,6,.14],26).real
rows=[]
for gap in [.01,.02,.05,.1,.25,.5,.75,1,1.25]:
 u=m+gap;v=m-gap
 q=[h(u)+u*d(u),d(u),7,.14]
 def slow(kd):return [h(v)+v*kd,kd,7,.14]
 def fun(kd):
  p=slow(kd)
  z=2j*np.pi*np.linspace(.05,5,8001)
  return max(abs((derivative(z,p)-derivative(z,q)).imag))
 B=7+.4*v-v*v
 bottom=max((8-h(v))/v,d(v),2)
 top=min(6,(1-.14**2*B/2)*np.exp(-.14*v)/.14-1.e-6,(20-h(v))/v)
 if top<=bottom:continue
 x=minimize_scalar(fun,bounds=(bottom,top),method='bounded',options={'xatol':1.e-11})
 p=slow(x.x)
 if not (x.success and abs(-collocate(p,26).real-v)<1.e-5 and abs(-collocate(q,26).real-u)<1.e-5):continue
 for r,t in [(v,p),(u,q)]:
  E=t[1]*np.exp(.14*r);B=7+.4*r-r*r
  assert min(t[:2])>=2 and 8<=t[0]<=20 and t[1]<=6
  assert abs(D(-r,t))<1e-11 and E+.4-2*r-.14*B>=-1e-10 and E*.14+B*.14**2/2<1 and B>0
 L=refined_max(lambda f:abs((derivative(2j*np.pi*f,p)-derivative(2j*np.pi*f,q)).imag))
 rows.append([gap,v,u,*p[:2],*q[:2],L,L/gap**2])
r=pd.DataFrame(rows,columns='gap slow fast k1 d1 k2 d2 L scaled'.split())
print(r.to_string(index=False));r.to_csv(out/'tangent.csv',index=False)
