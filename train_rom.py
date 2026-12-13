"""
Offline snapshot/POD and modal-regression training scaffold.
Requires numpy, scipy, scikit-learn.
This script creates FEM snapshots and trains a reduced modal regressor.
"""
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
N=32; L=1.; E=210e9; I=1.2e-6
def fem(load_kN,load_x,weak_x,loss):
    nd=2*(N+1); K=np.zeros((nd,nd)); F=np.zeros(nd); dx=L/N
    for e in range(N):
        x=(e+.5)/N; EI=E*I
        if abs(x-weak_x)<.055: EI*=1-loss
        le=dx; fac=EI/le**3
        ke=fac*np.array([[12,6*le,-12,6*le],[6*le,4*le**2,-6*le,2*le**2],[-12,-6*le,12,-6*le],[6*le,2*le**2,-6*le,4*le**2]])
        ids=[2*e,2*e+1,2*e+2,2*e+3]; K[np.ix_(ids,ids)]+=ke
    e=min(N-1,int(load_x*N)); r=load_x*N-e
    F[2*e]-=load_kN*1000*(1-r); F[2*(e+1)]-=load_kN*1000*r
    u=np.zeros(nd); u[2:]=np.linalg.solve(K[2:,2:],F[2:])
    return u[::2]
def main():
    X=[]; Y=[]
    for load in np.linspace(2,20,8):
      for xp in np.linspace(.05,.95,15):
       for xw in np.linspace(.15,.85,6):
        for loss in [0,.2,.4,.6]:
         X.append([load,xp,xw,loss]);Y.append(fem(load,xp,xw,loss))
    X=np.asarray(X);Y=np.asarray(Y);mean=Y.mean(axis=0);center=Y-mean
    U,s,Vt=np.linalg.svd(center,full_matrices=False);energy=np.cumsum(s*s)/sum(s*s)
    rank=int(np.searchsorted(energy,.999)+1);basis=Vt[:rank].T;coef=center@basis
    model=make_pipeline(PolynomialFeatures(2),Ridge(alpha=1e-5));model.fit(X,coef)
    np.savez("rom_trained.npz",mean=mean,basis=basis,coef_model=model.named_steps["ridge"].coef_,intercept=model.named_steps["ridge"].intercept_,poly_powers=model.named_steps["polynomialfeatures"].powers_)
    print(f"Snapshots: {len(X)}; retained modes: {rank}; captured energy: {energy[rank-1]:.5f}")
    print("Saved rom_trained.npz. Export model coefficients for browser inference before claiming deployed ML prediction.")
if __name__=="__main__":main()
