from model import *
from scipy.optimize import linprog
# Optimal sup residual on a finite band, plus a witness with small Hellinger distance.
def envelope(r,x,L):
 D=2*L*np.abs(x[:,None]-x)
 up=(r[None,:]+D).min(1);lo=(r[None,:]-D).max(1)
 t=(up+lo)/2
 eps=.5*np.max(np.abs(r[:,None]-r)-D)
 assert np.max(abs(r-t))<=eps+1.e-10
 assert np.max(abs(np.diff(t))-2*L*np.diff(x))<1e-10
 return r-t,eps
def lp(r,x,L):
 B=np.diff(np.eye(len(x)),axis=0)
 A=np.r_[np.c_[B,np.zeros(len(B))],np.c_[-B,np.zeros(len(B))],np.c_[np.eye(len(x)),-np.ones(len(x))],np.c_[-np.eye(len(x)),-np.ones(len(x))]]
 sol=linprog(np.r_[np.zeros(len(x)),1],A,np.r_[2*L*np.diff(x),2*L*np.diff(x),r,-r],bounds=(None,None))
 assert sol.success
 return sol.fun
def calculate():
 rng=np.random.default_rng(3249)
 for _ in range(60):
  x=np.sort(rng.uniform(.3,30,20));r=rng.normal(size=len(x));L=rng.random()
  assert abs(lp(r,x,L)-envelope(r,x,L)[1])<1.e-7
 P=[10.5,5,7,.14];Q=[9.5,3.25,7,.14]
 rows=[]
 for T in [30,45,60,120,240]:
  f=np.arange(int(np.ceil(.05*T)),5*T+1)/T;x=2*np.pi*f
  r=np.log(G2(f,P)/G2(f,Q))
  for L in [0,.05,.10,.125,.15,.175,.2,.225,.24,.245,.25]:
   diff,eps=envelope(r,x,L)
   for R in [1,2,3,6]:
    logB2=-2*R*np.log(np.cosh(diff/2)).sum()
    risk=.5*(1-np.sqrt(-np.expm1(logB2)))
    rows.append([T,R,L,len(x),eps,logB2,risk])
 d=pd.DataFrame(rows,columns='duration repeats L bins epsilon logAffinitySquared riskLower'.split())
 d.to_csv(out/'finite.csv',index=False)
 print(d.query("duration==60 and repeats==3").round(6).to_string(index=False))
 # independent Gaussian coefficients, known pair test via exact likelihood ratios
 sim=[]
 for L in [.10,.15,.20,.225,.25]:
  f=np.arange(3,301)/60;r=np.log(G2(f,P)/G2(f,Q))
  e,_=envelope(r,2*np.pi*f,L)
  z=rng.gamma(3,1,(20000,len(f)))
  p=3*e.sum()+z@(np.exp(-e)-1)
  q=-3*e.sum()+z@(np.exp(e)-1)
  risk=lambda w:np.mean((w< -1e-12)+.5*(abs(w)<=1e-12))
  actual=(risk(p)+risk(q))/2
  lower=d.query("duration==60 and repeats==3 and L==@L").riskLower.iloc[0]
  assert actual+0.015>=lower and actual<.515
  sim.append([L,lower,actual])
 print(sim)
 pd.DataFrame(sim,columns=['L','bound','oracleError']).to_csv(out/'finite_oracle.csv',index=False)
if __name__=='__main__':calculate()
