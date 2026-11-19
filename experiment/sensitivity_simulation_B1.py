"""Sensitivity analysis of arm B1 (thesis v26, Section 4.3.3 and Appendix D, Table 7). Copied unchanged from the thesis folder.

Usage: uv run python experiment/sensitivity_simulation_B1.py   (400 replications per beta; takes a while)
"""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2
rng=np.random.default_rng(1)
J=8
def sim(N,bs,gpos):
    S=rng.integers(0,2,(N,J,3)).astype(float)
    P=np.zeros((N,J,7))
    for n in range(N):
        perm=rng.permutation(J)
        for j in range(J):
            if perm[j]>0: P[n,j,perm[j]-1]=1
    X=np.concatenate([S,P],2)
    beta=np.r_[bs,gpos]
    U=X@beta+rng.gumbel(size=(N,J))
    y=U.argmax(1)
    return X,y
def nll(b,X,y):
    v=X@b; v=v-v.max(1,keepdims=True)
    return -(v[np.arange(len(y)),y]-np.log(np.exp(v).sum(1))).sum()
def fit(X,y):
    r=minimize(nll,np.zeros(X.shape[2]),args=(X,y),method='BFGS'); return r.fun
def power(N,bs,reps=300):
    hit=0; hit1=0
    for _ in range(reps):
        X,y=sim(N,bs,np.zeros(7))
        full=fit(X,y); red=fit(X[:,:,3:],y)
        if 2*(red-full)>chi2.ppf(.95,3): hit+=1
        red1=fit(X[:,:,1:],y)
        if 2*(red1-full)>chi2.ppf(.95,1): hit1+=1
    return hit/reps,hit1/reps
import sys
for b in [0.25,0.3,0.35,0.4,0.45,0.5]:
    j,s=power(250,[b,0,0],reps=400)
    p=np.exp(b)/(np.exp(b)+7)
    print(f"beta={b}: P(signal, rest without)={p*100:.1f}% joint3={j:.2f} single={s:.2f}",flush=True)
