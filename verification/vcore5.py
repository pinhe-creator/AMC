#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Independent re-implementation used to verify the theorems of the paper
WITHOUT reusing panic_contagion.py: the MMCA map, the threshold operator
and the lifetime formulas are coded from the model definition in Sec. 3-4
of the paper.  Run with:  python3 vcore5.py
(vcore2/3/4/5 reuse the helper definitions at the top of vcore.py.)
"""
import numpy as np
exec(open('/home/claude/verify/vcore.py').read().split('print("="*70); print("TEST 1')[0])
rng=np.random.default_rng(11)
def ba_adj(N,m,rg):
    targets=list(range(m)); repeated=list(range(m)); E=[]
    for v in range(m,N):
        E += [(v,t) for t in targets]; repeated += targets + [v]*m
        targets = list(rg.choice(repeated, m, replace=False))
    Adj=np.zeros((N,N))
    for u,v in E: Adj[u,v]=Adj[v,u]=1.0
    return Adj
N=1000
Bb=ba_adj(N,3,rng); Ab=ba_adj(N,3,rng)
kB=Bb.sum(1); kA=Ab.sum(1)
orderB=np.argsort(-kB); orderA=np.argsort(-kA)
permP=np.empty(N,dtype=int); permP[orderB]=orderA
permN=np.empty(N,dtype=int); permN[orderB]=orderA[::-1]
A_pos=Ab[np.ix_(permP,permP)]; A_neg=Ab[np.ix_(permN,permN)]
gl=lambda x:1/(1+x); ge=lambda x:np.exp(-x)
print(" cfg (lam,delta,kappa,mu,gp,g) : ratio-1 at gr = 0 / 3 / 8 / 20 / 50")
cfgs=[(0.35,0.5,0.4,0.4,0.4,gl,'base lomax'),
      (0.35,0.5,1.0,0.4,0.4,gl,'kappa=1'),
      (0.15,0.5,1.0,0.4,0.4,gl,'low lam k=1'),
      (0.10,0.6,1.0,0.4,0.4,gl,'lam near lcA'),
      (0.35,0.5,1.0,0.7,0.1,ge,'exp g, gp=.1 mu=.7'),
      (0.10,0.6,1.0,0.7,0.1,ge,'exp g low lam'),
      (0.05,0.6,1.0,0.4,0.8,ge,'v.low lam gp=.8')]
for lam,delta,kappa,mu,gp,g,tag in cfgs:
    row=[]
    for gr in (0,3,8,20,50):
        bp,_=theta_bc(A_pos,Bb,lam,delta,kappa,None,mu,gp,gr,g)
        bn,_=theta_bc(A_neg,Bb,lam,delta,kappa,None,mu,gp,gr,g)
        row.append(bp/bn-1)
    print(f"  {tag:22s}: "+" / ".join(f"{x:+.3f}" for x in row))
