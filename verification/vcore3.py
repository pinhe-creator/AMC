#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Independent re-implementation used to verify the theorems of the paper
WITHOUT reusing panic_contagion.py: the MMCA map, the threshold operator
and the lifetime formulas are coded from the model definition in Sec. 3-4
of the paper.  Run with:  python3 vcore3.py
(vcore2/3/4/5 reuse the helper definitions at the top of vcore.py.)
"""
import numpy as np
kA,kB_=7,6
lam,delta,mu,gp=0.04,0.5,0.1,1.0
gfun=lambda x:np.exp(-x)
bc_hom=mu/kB_
def hom_step(st,kappa,beta,gr):
    pAS,pUI,pAI=st
    pUS=1-pAS-pUI-pAI; pA=pAS+pAI; pI=pUI+pAI
    r=(1-lam*pA)**kA; rho=r*(1-kappa)
    qU=(1-beta*pI)**kB_; qA=(1-gp*beta*pI)**kB_
    nu=mu*gfun(gr*pA)
    AS=(pUS*(1-r)+pAS*(1-delta))*qA+(pUI*(1-rho)+pAI*(1-delta))*nu
    UI=(pUS*r+pAS*delta)*(1-qU)+(pUI*rho+pAI*delta)*(1-mu)
    AI=(pUS*(1-r)+pAS*(1-delta))*(1-qA)+(pUI*(1-rho)+pAI*(1-delta))*(1-nu)
    return np.array([AS,UI,AI])

def survives_cont(gr,kappa,fac,iters=80000):
    # continuation: converge endemic well above bc, then lower beta gradually to fac*bc
    st=np.array([0.0,0.3,0.3])
    for b in np.linspace(1.3*bc_hom, fac*bc_hom, 25):
        for _ in range(4000): st=hom_step(st,kappa,b,gr)
        if st[1]+st[2] < 1e-7: return False
    for _ in range(iters): st=hom_step(st,kappa,fac*bc_hom,gr)
    return (st[1]+st[2])>1e-5

def gr_star(kappa,fac):
    lo,hi=0.05,400.0
    if not survives_cont(hi,kappa,fac): return np.inf
    for _ in range(30):
        mid=np.sqrt(lo*hi)
        if survives_cont(mid,kappa,fac): hi=mid
        else: lo=mid
    return hi

def gr_star_pred(kappa):
    m=1-(1-delta)*(1-mu); zeta=kappa*(1-mu)/m; al=kappa/(delta-lam*kA)
    RHS=(1+zeta)*(1+delta*zeta+zeta*(1-delta))+mu*(1+zeta)**2*(kB_-1)/(2*kB_)
    LHS=al*(kappa+(1-delta)*zeta)
    return RHS/LHS

for kap in (1.0,0.2):
    for fac in (0.985,0.997,0.9995):
        print(f"  kappa={kap}: fac={fac}  gr*_num={gr_star(kap,fac):8.3f}   pred={gr_star_pred(kap):8.3f}")
