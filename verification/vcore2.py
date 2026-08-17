#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Independent re-implementation used to verify the theorems of the paper
WITHOUT reusing panic_contagion.py: the MMCA map, the threshold operator
and the lifetime formulas are coded from the model definition in Sec. 3-4
of the paper.  Run with:  python3 vcore2.py
(vcore2/3/4/5 reuse the helper definitions at the top of vcore.py.)
"""
import numpy as np
exec(open('/home/claude/verify/vcore.py').read().split('print("="*70); print("TEST 1')[0])  # reuse defs only
rng = np.random.default_rng(7)

print("="*70); print("TEST 6: A7 monotonicity d beta_c/d kappa <= 0 (random draws)")
viol=0; tested=0; maxpos=-1
for t in range(60):
    N=120; A=er_adj(N,6,rng); B=er_adj(N,6,rng)
    lam=rng.uniform(0.1,0.8); delta=rng.uniform(0.1,0.9); mu=rng.uniform(0.1,0.9)
    gp=rng.uniform(0.05,1.0); gr=rng.uniform(0.2,8.0)
    gfun=[lambda x:1/(1+x), lambda x:np.exp(-x), lambda x:np.exp(-x**2)][t%3]
    a0,_=awareness_fp(A,lam,delta)
    if a0.mean()<1e-6: continue
    ks=np.linspace(0,1,6); bcs=[]
    for k in ks:
        bc,_=theta_bc(A,B,lam,delta,k,None,mu,gp,gr,gfun); bcs.append(bc)
    d=np.diff(bcs); tested+=1
    if np.any(d>1e-12): viol+=1; maxpos=max(maxpos,d.max())
print(f"  tested {tested} draws; violations of monotone-decreasing: {viol} (max pos step {maxpos:.2e})")

print("="*70); print("TEST 7: A7' sign flip at nu_AI/mu = 1 (rescue channel)")
N=300; A=er_adj(N,7,rng); B=er_adj(N,6,rng); kB=B.sum(1); kB[kB==1e300]=1
lam,delta,mu,gp = 0.35,0.5,0.4,0.4
g_l = lambda x: 1/(1+x)
def bc_rescue(kappa, gr, gs):
    a0,r = awareness_fp(A,lam,delta)
    rho=r*(1-kappa); kBl=B.sum(1); kBl[kBl==0]=1
    Phi=(B@a0)/kBl
    nu = mu*(g_l(gr*Phi)+gs*Phi)
    nu = np.clip(nu,1e-9,0.999)
    LU,LA,_ = lifetimes(rho,nu,mu,delta)
    Theta=(1-a0)*LU+gp*a0*LA
    return 1/np.max(np.real(np.linalg.eigvals(Theta[:,None]*B.T))), nu.mean()/mu
for gr,gs in [(3.0,0.0),(3.0,0.5),(3.0,1.0),(3.0,1.39),(3.0,1.6),(0.0,0.0),(0.0,1.0),(6.0,3.0)]:
    b0,nr0=bc_rescue(0.0,gr,gs); b1,nr1=bc_rescue(1.0,gr,gs)
    print(f"  gr={gr:4.1f} gs={gs:4.2f}  <nu>/mu={nr0:6.3f}  bc(k=1)-bc(k=0)={b1-b0:+.3e}  -> kappa {'harmful' if b1<b0-1e-12 else ('beneficial' if b1>b0+1e-12 else 'inert')}")

print("="*70); print("TEST 8: shape regimes of beta_c(lambda), refined grid")
N=400; A=er_adj(N,7,rng); B=er_adj(N,6,rng)
LmaxA=np.max(np.real(np.linalg.eigvals(A)))
def shape_scan(delta,kappa,mu,gp,gr,gfun,label):
    lamcA=delta/LmaxA
    grid=np.array([0.5,0.8,0.95,1.0,1.02,1.05,1.1,1.15,1.2,1.3,1.45,1.6,1.8,2.0,2.5,3,4,6,8,12,20,40])*lamcA
    grid=grid[grid<=1.0]
    bcs=[theta_bc(A,B,l,delta,kappa,None,mu,gp,gr,gfun)[0] for l in grid]
    bcs=np.array(bcs); d=np.sign(np.diff(bcs)); d=d[d!=0]
    changes=(np.diff(d)!=0).sum()
    lo=bcs.argmin(); hi=bcs.argmax()
    print(f"  {label}: sign changes={changes}  bc[0]={bcs[0]:.4f} min={bcs.min():.4f}@{grid[lo]/lamcA:.2f}lamcA max={bcs.max():.4f}@{grid[hi]/lamcA:.2f}lamcA bc[-1]={bcs[-1]:.4f}")
    return grid,bcs
shape_scan(0.2,1.0,0.7,0.05,10.0,lambda x:np.exp(-x),"U-target   (exp g, gp=.05,k=1)")
shape_scan(0.15,0.0,0.7,0.25,3.0,lambda x:np.exp(-x**2),"invU-target(Weib g, gp=.25,k=0)")
shape_scan(0.2,1.0,0.7,0.05,0.0,lambda x:np.exp(-x),"suppression-only (gr=0)")

print("="*70); print("TEST 9: scalar map — kappa=0 forward; hysteresis; gamma_r* vs closed-form B~ prediction")
kA,kB_=7,6
def hom_step(st,lam,delta,kappa,beta,mu,gp,gr,gfun):
    pAS,pUI,pAI=st
    pUS=1-pAS-pUI-pAI; pA=pAS+pAI; pI=pUI+pAI
    r=(1-lam*pA)**kA; rho=r*(1-kappa)
    qU=(1-beta*pI)**kB_; qA=(1-gp*beta*pI)**kB_
    nu=mu*gfun(gr*pA)
    AS=(pUS*(1-r)+pAS*(1-delta))*qA+(pUI*(1-rho)+pAI*(1-delta))*nu
    UI=(pUS*r+pAS*delta)*(1-qU)+(pUI*rho+pAI*delta)*(1-mu)
    AI=(pUS*(1-r)+pAS*(1-delta))*(1-qA)+(pUI*(1-rho)+pAI*(1-delta))*(1-nu)
    return np.array([AS,UI,AI])
lam,delta,mu,gp=0.04,0.5,0.1,1.0
gfun=lambda x:np.exp(-x)
bc_hom=mu/kB_   # a0=0 regime: lam<lam_cA=0.5/7
def survives_below(gr,kappa,fac=0.985,iters=30000):
    st=np.array([0.0,0.30,0.30])
    for _ in range(iters): st=hom_step(st,lam,delta,kappa,fac*bc_hom,mu,gp,gr,gfun)
    return (st[1]+st[2])>1e-4
print("  kappa=0, gr=100, beta=0.985 bc: endemic below threshold? ->", survives_below(100.0,0.0), "(claim: False = forward)")
print("  kappa=1, gr=20 , beta=0.985 bc: endemic below threshold? ->", survives_below(20.0,1.0), "(claim: True = backward)")
# closed-form B~ predictions for gamma_r* (gp=1 so T_redir=0)
def gr_star_pred(kappa):
    m=1-(1-delta)*(1-mu); zeta=kappa*(1-mu)/m; al=kappa/(delta-lam*kA)
    RHS=(1+zeta)*(1+delta*zeta+zeta*(1-delta))+mu*(1+zeta)**2*(kB_-1)/(2*kB_)
    LHS=al*(kappa+(1-delta)*zeta)
    return RHS/LHS
def gr_star_num(kappa):
    lo,hi=0.05,400.0
    if not survives_below(hi,kappa): return np.inf
    for _ in range(40):
        mid=np.sqrt(lo*hi)
        if survives_below(mid,kappa): hi=mid
        else: lo=mid
    return hi
for kap in (1.0,0.4,0.2,0.1):
    print(f"  kappa={kap:4.1f}: predicted gr* = {gr_star_pred(kap):8.3f}   bisected gr* = {gr_star_num(kap):8.3f}")
