#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Independent re-implementation used to verify the theorems of the paper
WITHOUT reusing panic_contagion.py: the MMCA map, the threshold operator
and the lifetime formulas are coded from the model definition in Sec. 3-4
of the paper.  Run with:  python3 vcore4.py
(vcore2/3/4/5 reuse the helper definitions at the top of vcore.py.)
"""
import numpy as np
exec(open('/home/claude/verify/vcore.py').read().split('print("="*70); print("TEST 1')[0])
rng=np.random.default_rng(11)

def ba_adj(N,m,rg):
    targets=list(range(m)); repeated=list(range(m)); E=[]
    for v in range(m,N):
        E += [(v,t) for t in targets]
        repeated += targets + [v]*m
        targets = list(rg.choice(repeated, m, replace=False))
    Adj=np.zeros((N,N))
    for u,v in E: Adj[u,v]=Adj[v,u]=1.0
    return Adj

print("TEST 10: interlayer degree-correlation sign reversal (MMCA level, BA/BA)")
N=1000
Bb=ba_adj(N,3,rng); Ab=ba_adj(N,3,rng)
kB=Bb.sum(1); kA=Ab.sum(1)
orderB=np.argsort(-kB); orderA=np.argsort(-kA)
permP=np.empty(N,dtype=int); permP[orderB]=orderA          # align ranks: positive corr
permN=np.empty(N,dtype=int); permN[orderB]=orderA[::-1]    # anti-align: negative corr
A_pos=Ab[np.ix_(permP,permP)]; A_neg=Ab[np.ix_(permN,permN)]
from scipy.stats import spearmanr
print("  spearman(kA,kB): pos-aligned",spearmanr(A_pos.sum(1),kB).statistic," neg-aligned",spearmanr(A_neg.sum(1),kB).statistic)
lam,delta,kappa,mu,gp=0.35,0.5,0.4,0.4,0.4
g=lambda x:1/(1+x)
for gr in (0.0,0.5,1.0,1.5,2.0,3.0,5.0,8.0):
    bp,_=theta_bc(A_pos,Bb,lam,delta,kappa,None,mu,gp,gr,g)
    bn,_=theta_bc(A_neg,Bb,lam,delta,kappa,None,mu,gp,gr,g)
    print(f"  gr={gr:4.1f}: bc(pos)/bc(neg)-1 = {bp/bn-1:+.4f}")

print("="*70); print("TEST 11: core-periphery localization of Perron vector (MMCA level)")
def core_periph(N,fcore,p_ratio,ktot,rg):
    nc=int(N*fcore)
    # edge budget: choose p_pp, with p_cc=p_ratio^2*p_pp, p_cp=p_ratio*p_pp, mean degree ktot
    w=np.ones(N); w[:nc]=p_ratio
    P=np.outer(w,w); P*= ktot*N/ P.sum()/1.0
    P=np.minimum(P/ (N-1) * N,0.98); np.fill_diagonal(P,0)
    M=(rg.random((N,N))<np.triu(P,1)); M=M|M.T
    return M.astype(float), nc
for pr in (1,8,32):
    Bcp,nc=core_periph(2000,0.10,pr,6.0,rng)
    Acp=er_adj(2000,7,rng)
    bcv,info=theta_bc(Acp,Bcp,lam,delta,kappa,None,mu,gp,3.0,g)
    M=info['Theta'][:,None]*Bcp.T
    vals,vecs=np.linalg.eig(M); idx=np.argmax(np.real(vals))
    v=np.abs(np.real(vecs[:,idx])); v/=v.sum()
    ipr=(v**2).sum(); neff=1/ipr; corew=v[:nc].sum()
    print(f"  p_ratio={pr:3d}: beta_c={bcv:.4f}  N_eff={neff:7.1f} (N=2000, core=200)  core Perron weight={corew:.3f}")
