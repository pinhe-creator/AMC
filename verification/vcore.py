#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Independent re-implementation used to verify the theorems of the paper
WITHOUT reusing panic_contagion.py: the MMCA map, the threshold operator
and the lifetime formulas are coded from the model definition in Sec. 3-4
of the paper.  Run with:  python3 vcore.py
(vcore2/3/4/5 reuse the helper definitions at the top of vcore.py.)
"""
import numpy as np
rng = np.random.default_rng(42)

def er_adj(N, kmean, rg):
    p = kmean/(N-1)
    M = rg.random((N,N)) < p
    M = np.triu(M,1); M = M | M.T
    return M.astype(float)

def awareness_fp(A, lam, delta, tol=1e-14, iters=20000, a0=None):
    N = A.shape[0]
    a = np.full(N, 0.5) if a0 is None else a0.copy()
    for _ in range(iters):
        r = np.prod(1 - lam*A*a[None,:], axis=1)   # r_i = prod_j (1 - lam A_ij a_j)
        an = (1-a)*(1-r) + a*(1-delta)
        if np.max(np.abs(an-a)) < tol: a = an; break
        a = an
    r = np.prod(1 - lam*A*a[None,:], axis=1)
    return a, r

def lifetimes(rho, nu, mu, delta):
    x = 1-mu; y = 1-nu
    D = (1-rho*x)*(1-(1-delta)*y) - delta*x*(1-rho)*y
    LU = (1+(delta-rho)*y)/D
    LA = (1+(delta-rho)*x)/D
    return LU, LA, D

def theta_bc(A, B, lam, delta, kappa, beta_dummy, mu, gp, gr, g):
    a0, r = awareness_fp(A, lam, delta)
    rho = r*(1-kappa)
    kB = B.sum(1); kB[kB==0]=1
    Phi = (B@a0)/kB
    nu = mu*g(gr*Phi)
    LU, LA, D = lifetimes(rho, nu, mu, delta)
    Theta = (1-a0)*LU + gp*a0*LA
    M = Theta[:,None]*B.T
    lam_max = np.max(np.real(np.linalg.eigvals(M)))
    return 1.0/lam_max, dict(a0=a0,r=r,rho=rho,Phi=Phi,nu=nu,LU=LU,LA=LA,Theta=Theta,D=D)

# ---------- full nonlinear MMCA map (independent implementation of §1.3) ----------
def mmca_step(A,B,kB,state, lam,delta,kappa,beta,mu,gp,gr,g):
    pAS,pUI,pAI = state
    pUS = 1-pAS-pUI-pAI
    pA = pAS+pAI; pI = pUI+pAI
    r  = np.prod(1 - lam*A*pA[None,:], axis=1)
    rho= r*(1-kappa)
    qU = np.prod(1 - beta*B*pI[None,:], axis=1)
    qA = np.prod(1 - gp*beta*B*pI[None,:], axis=1)
    Phi= (B@pA)/kB
    nu = mu*g(gr*Phi)
    AS = (pUS*(1-r)+pAS*(1-delta))*qA + (pUI*(1-rho)+pAI*(1-delta))*nu
    UI = (pUS*r+pAS*delta)*(1-qU)   + (pUI*rho+pAI*delta)*(1-mu)
    AI = (pUS*(1-r)+pAS*(1-delta))*(1-qA) + (pUI*(1-rho)+pAI*(1-delta))*(1-nu)
    return np.array([AS,UI,AI])

print("="*70); print("TEST 1: probability conservation + A9 exact closure (random state)")
N=200; A=er_adj(N,7,rng); B=er_adj(N,6,rng); kB=B.sum(1); kB[kB==0]=1
lam,delta,kappa,mu,gp,gr = 0.35,0.5,0.4,0.4,0.4,3.0
g = lambda x: 1/(1+x)
st = rng.random((3,N))*0.25
new = mmca_step(A,B,kB,st,lam,delta,kappa,0.12,mu,gp,gr,g)
pUS_new = 1-new.sum(0)
print("  min pUS' =", pUS_new.min(), " (>=0 ok); max total err vs 1:", np.max(np.abs(new.sum(0)+pUS_new-1)))
# A9: a' = (1-a)(1-r)+a(1-delta)+kappa*r*pUI
pAS,pUI,pAI = st; pA=pAS+pAI
r = np.prod(1 - lam*A*pA[None,:], axis=1)
a_pred = (1-pA)*(1-r)+pA*(1-delta)+kappa*r*pUI
a_new = new[0]+new[2]
print("  A9 closure max err:", np.max(np.abs(a_pred-a_new)))

print("="*70); print("TEST 2: Theorem 1 threshold vs TRUE Jacobian of independent implementation")
bc, info = theta_bc(A,B,lam,delta,kappa,None,mu,gp,gr,g)
a0 = info['a0']
print("  lam_cA=delta/Lmax(A):", delta/np.max(np.real(np.linalg.eigvals(A))), " lam=",lam, " a0 mean=",a0.mean())
print("  formula beta_c =", bc)
# analytic 2N linear operator at beta
def analytic_op(beta):
    rho=info['rho']; nu=info['nu']; x=1-mu; y=1-nu
    S = np.zeros((2*N,2*N))
    S[:N,:N]  = np.diag(rho*x);      S[:N,N:]  = np.diag(np.full(N,delta*x))
    S[N:,:N]  = np.diag((1-rho)*y);  S[N:,N:]  = np.diag((1-delta)*y)
    K = np.zeros((2*N,2*N))
    BT = B.T
    K[:N,:N] = (1-a0)[:,None]*BT; K[:N,N:] = (1-a0)[:,None]*BT
    K[N:,:N] = (gp*a0)[:,None]*BT; K[N:,N:] = (gp*a0)[:,None]*BT
    return S + beta*K
op = analytic_op(bc)
rho_op = np.max(np.abs(np.linalg.eigvals(op)))
print("  spectral radius of ANALYTIC 2N operator at formula beta_c:", rho_op, "(claim: =1)")
# numerical Jacobian of the true map wrt (pUI,pAI) at DFE
def num_jac(beta, h=1e-7):
    base = np.array([a0, np.zeros(N), np.zeros(N)])
    J = np.zeros((2*N,2*N))
    for blk in range(2):           # perturb pUI (blk 0) / pAI (blk 1)
        for j in range(N):
            sp = base.copy(); sp[1+blk,j]+=h
            sm = base.copy(); sm[1+blk,j]-=h
            fp = mmca_step(A,B,kB,sp,lam,delta,kappa,beta,mu,gp,gr,g)
            fm = mmca_step(A,B,kB,sm,lam,delta,kappa,beta,mu,gp,gr,g)
            col = (fp-fm)/(2*h)
            J[:N, blk*N+j] = col[1]; J[N:, blk*N+j] = col[2]
    return J
Jn = num_jac(bc)
print("  ||numerical Jacobian - analytic op||_max:", np.max(np.abs(Jn-op)))
print("  spectral radius of NUMERICAL Jacobian at beta_c:", np.max(np.abs(np.linalg.eigvals(Jn))))
# cross-check block-triangularity: d(eps')/d(pAS) ~ 0 at DFE
h=1e-7; jcols=[]
for j in rng.choice(N,5,replace=False):
    sp=np.array([a0.copy(),np.zeros(N),np.zeros(N)]); sp[0,j]+=h
    sm=np.array([a0.copy(),np.zeros(N),np.zeros(N)]); sm[0,j]-=h
    fp=mmca_step(A,B,kB,sp,lam,delta,kappa,bc,mu,gp,gr,g); fm=mmca_step(A,B,kB,sm,lam,delta,kappa,bc,mu,gp,gr,g)
    jcols.append(np.max(np.abs((fp-fm)[1:]/(2*h))))
print("  max |d eps'/d pAS| over 5 probe cols:", max(jcols), "(claim ~0)")

print("="*70); print("TEST 3: nonlinear MMCA extinction/endemic bracketing")
for fac in (0.97, 1.05):
    st = np.array([a0.copy(), np.full(N,1e-3), np.zeros(N)])
    for _ in range(8000):
        st = mmca_step(A,B,kB,st,lam,delta,kappa,fac*bc,mu,gp,gr,g)
    print(f"  beta={fac:.2f}*beta_c ->  rho_I = {(st[1]+st[2]).mean():.3e}")

print("="*70); print("TEST 4: lifetime formulas vs direct absorbing-chain solve; phi convention")
i = 7
rho_i, nu_i = info['rho'][i], info['nu'][i]
x=1-mu; y=1-nu_i
Msys = np.array([[1-rho_i*x, -(1-rho_i)*y],[-delta*x, 1-(1-delta)*y]])
Lsol = np.linalg.solve(Msys, np.ones(2))
print("  L closed-form vs linear solve:", (info['LU'][i],info['LA'][i]), Lsol)
# phi with start-of-step label convention
Mu_sys = np.array([[1-rho_i*x, -(1-rho_i)*y],[-delta*x, 1-(1-delta)*y]])
rhs = np.array([0.0,1.0])
Msol = np.linalg.solve(Mu_sys, rhs)
phiU = Msol[0]/Lsol[0]; phiA = Msol[1]/Lsol[1]
fU = (1-rho_i)*y/(1+(delta-rho_i)*y); fA = (1-rho_i*x)/(1+(delta-rho_i)*x)
print("  phi (start-of-step conv): computed", (phiU,phiA), " formula", (fU,fA))

print("="*70); print("TEST 5: degeneration ladder")
g1 = lambda x: np.ones_like(np.asarray(x,dtype=float))
bc_g1_k0,_ = theta_bc(A,B,lam,delta,0.0,None,mu,gp,0.0,g1)
bc_g1_k1,_ = theta_bc(A,B,lam,delta,1.0,None,mu,gp,0.0,g1)
a0d,_ = awareness_fp(A,lam,delta)
M07 = (1-(1-gp)*a0d)[:,None]*B.T
bc07 = mu/np.max(np.real(np.linalg.eigvals(M07)))
print("  g=1: bc(kappa=0)-bc(kappa=1) =", bc_g1_k0-bc_g1_k1, " (claim: exactly 0)")
print("  g=1: bc vs [07] decoupling formula:", bc_g1_k0-bc07)
bc_single,_ = theta_bc(A,B,1e-9,delta,0.0,None,mu,1.0,0.0,g1)
bc_sis = mu/np.max(np.real(np.linalg.eigvals(B)))
print("  gp=1,a0=0: bc vs mu/Lmax(B):", bc_single-bc_sis)
