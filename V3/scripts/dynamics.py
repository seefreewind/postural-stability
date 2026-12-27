"""Parameters divided by ankle inertia. Angular frequency in rad/s."""
import numpy as np
from scipy.optimize import root
from scipy.linalg import eigvals
from scipy.signal import butter,sosfreqz
import pandas as pd
from itertools import product
from pathlib import Path
out=Path('results')
def D(z,p):
    k,d,a,t=p
    return z*z+.4*z-a+(k+d*z)*np.exp(-t*z)
def critical(p):
    k,d,a,t=p
    if k<=a:return 0.
    b=2*a+.4**2-d**2
    w=np.sqrt((-b+np.sqrt(b*b+4*(k*k-a*a)))/2)
    return (np.arctan2(d*w,k)+np.arctan2(.4*w,a+w*w))/w
def collocate(p,N=18):
    k,d,a,t=p
    x=np.cos(np.arange(N+1)*np.pi/N)
    c=(-1.)**np.arange(N+1); c[[0,-1]]*=2
    L=(c[:,None]/c)/(x[:,None]-x+np.eye(N+1))
    L-=np.diag(L.sum(1))
    A=np.kron(L*2/t,np.eye(2))
    A[:2]=0
    A[:2,:2]=[[0,1],[a,-.4]]
    A[1,-2:]=[-k,-d]
    z=eigvals(A)
    return z[z.real.argmax()]
def independent(p):
    # Direct complex Newton iteration from a coarse independent grid
    k,d,a,t=p
    z=np.array([r+1j*y for r in (-12,-4,-1,0,2) for y in np.arange(0,70,2)])
    with np.errstate(all='ignore'):
        for i in range(60):
            z-=D(z,p)/(2*z+.4+(d-t*(k+d*z))*np.exp(-t*z))
        z=z[abs(D(z,p))<1e-7]
    return z[z.real.argmax()]
def count(p,r):
    # On Re z >= r, triangle inequality bounds all roots inside radius R.
    k,d,a,t=p
    R=.4+d*np.exp(-t*r)+np.sqrt(a+k*np.exp(-t*r))+2+abs(r)
    points=np.array([r-1j*R,R-1j*R,R+1j*R,r+1j*R,r-1j*R])
    z=np.concatenate([np.linspace(u,v,2049) for u,v in zip(points,points[1:])])
    angles=np.angle(D(z[1:],p)/D(z[:-1],p))
    assert np.max(abs(angles))<3.14
    return round(angles.sum()/(2*np.pi))
def G2(f,p,h=.94):
    w=2*np.pi*f
    return (1+1.15*h*w**2/9.81)**2/abs(D(1j*w,p))**2
def filtering(f):
    return abs(sosfreqz(butter(2,10,fs=100,output='sos'),worN=f,fs=100)[1])**4
def power(f,p,h=.94,fc=.45):
    return G2(f,p,h)*filtering(f)/(1+(f/fc)**2)
def grid(a):
    return np.array([p for p in product(np.arange(8.,20.01,.5),np.arange(2.,6.01,.25),[a],[.14]) if critical(p)>.145])
if __name__=='__main__':
    rows=[]
    for p in [*grid(6),*grid(7),[12,4,6,.20],[12,4,6,.28],[12,4,6,.35],[12,4,6,.42]]:
        z=collocate(p); b=independent(p)
        rows.append([*p,critical(p),-z.real,abs(z.imag),-b.real,abs(z.real-b.real)/max(1,abs(z.real)),abs(D(z,p)),count(p,z.real+.05),count(p,z.real-.05)])
    tab=pd.DataFrame(rows,columns='kp kd a tau tcrit M omega M_direct error residual right left'.split())
    tab.to_csv(out/'roots.csv',index=False)
    print(tab[['error','residual','right']].max(),tab.left.min(),flush=True)
    assert tab.error.max()<1e-4 and tab.right.max()==0 and tab.left.min()>0
    assert ((tab.tau<tab.tcrit)==(tab.M>0)).all()
    f=np.linspace(.05,5,2001)
    t=tab[(tab.tau==.14)&(tab.M>.10)].reset_index(drop=True)
    logg=np.log([G2(f,p) for p in t.iloc[:,:4].values])
    slope=np.gradient(logg,f*2*np.pi,axis=1)
    from scipy.spatial.distance import pdist,squareform
    dist=squareform(pdist(slope,'chebyshev'))/2
    delta=abs(np.subtract.outer(t.M.values,t.M.values))
    results=[]
    for gap in [.1,.25,.5,1,1.5,2]:
        if gap>delta.max():continue
        i,j=np.unravel_index(np.where(delta>=gap,dist,np.inf).argmin(),dist.shape)
        r=logg[i]-logg[j]
        s1=np.exp(logg[i]-r/2);s2=np.exp(logg[j]+r/2)
        results.append([gap,dist[i,j],*t.iloc[i,:6],*t.iloc[j,:6],max(abs(s1/s2-1))])
    df=pd.DataFrame(results,columns=['min_gap','Lstar']+[v+str(n) for n in (1,2) for v in t.columns[:6]]+['relative_error'])
    df.to_csv(out/'ambiguity.csv',index=False)
    print(df.to_string(index=False))
