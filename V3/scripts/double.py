from model import *
from scipy.optimize import minimize_scalar
def h(r):return (7+.4*r-r*r)*np.exp(-.14*r)
def d(r):return (2*r-.4)*np.exp(-.14*r)+.14*h(r)
def derivative(z,p):
 k,v,a,t=p
 return (2*z+.4+(v-t*(k+v*z))*np.exp(-t*z))/D(z,p)
def refined_max(fun):
 f=np.linspace(.05,5,20001)
 vals=fun(f)
 idx=np.where((vals[1:-1]>vals[:-2])&(vals[1:-1]>vals[2:]))[0]+1
 return max([vals[0],vals[-1]]+[-minimize_scalar(lambda x:-fun(x),bounds=(f[i-1],f[i+1]),method='bounded').fun for i in idx])
def test():
 m=-collocate([13,3.5,6,.14],26).real
 rows=[]
 for eta in [.001,.002,.005,.01,.02,.05,.1,.15,.2,.25,.3,.4,.5,.75,1.]:
  u=m+eta;v=m-eta;kd=d(u)
  p=[h(v)+kd*v,kd,7,.14];q=[h(u)+kd*u,kd,7,.14]
  assert min(p[0],q[0])>=8 and 2<=kd<=6
  for r,t in [(v,p),(u,q)]:
   B=7+.4*r-r*r;E=kd*np.exp(.14*r)
   assert B>0 and .14*E+B*.14**2/2<1 and E+.4-2*r-.14*B>=-1.e-12
   assert abs(D(-r,t))<1e-11 and abs(-collocate(t,28).real-r)<1e-5
  assert abs(derivative(2j*np.pi*.1,p))>0
  L=refined_max(lambda f:abs((derivative(2j*np.pi*f,p)-derivative(2j*np.pi*f,q)).imag))
  e=refined_max(lambda f:abs(np.log(G2(f,p)/G2(f,q))))
  # Nonasymptotic bound for the full band-limited sample, n=3*6000.
  bnd=.5*(1-np.sqrt(-np.expm1(-18000*e**2/8)))
  rows.append([eta,v,u,p[0],q[0],kd,q[0]-p[0],L,L/eta**2,e,bnd])
 t=pd.DataFrame(rows,columns='gap slow fast kslow kfast d kdiff L scaledL eps risk'.split())
 t.to_csv(out/'double.csv',index=False)
 print(t.round(7).to_string(index=False))
if __name__=='__main__':test()
