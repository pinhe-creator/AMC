#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase4_fss.py -- finite-size scaling of the metastable structure, and
                 more network realisations at the turning points.

  python3 phase4_fss.py qs  <N> <j>     QS at size N in {2500,5000,10000,20000},
                                        beta index j in 0..8 over 0.45..1.05 bc
                                        (bistable microfounded config, lam<lam_cA)
  python3 phase4_fss.py big <N> <chunk> 2%-seed ignition at size N, chunk 0..3
  python3 phase4_fss.py ens <reg> <net> threshold at the extremum lambda of regime
                                        reg in {u,iu} on network realisation net
                                        (4..13 -> 10 more networks; 1..3 exist)
  python3 phase4_fss.py fit
Results -> phase4_results/.  Same directory as phase1_mc.py etc.
"""
import sys, os, time, numpy as np
import scipy.sparse as sp
import phase2_config
import phase1_mc as m
from panic_contagion import er_sparse, awareness_fp, theta_and_bc, g_exponential
from phase1_mc import _save, _load, _survive, _b4_config, _logistic_fit, NBETA

m.RES = "phase4_results"; os.makedirs(m.RES, exist_ok=True)
BI = dict(m.BI)                                   # microfounded bistable config

def _nets_N(N):
    return er_sparse(N, 7, 3101 + N), er_sparse(N, 6, 3102 + N)

def cmd_qs(N, j):
    A, B = _nets_N(N)
    LB = float(abs(sp.linalg.eigs(B.asfptype(), k=1, return_eigenvectors=False)[0]))
    bc = BI['mu'] / LB                             # lam < lam_cA: bc = mu/Lambda_max(B) exactly
    betas = bc * np.linspace(0.45, 1.05, 9)
    relax, sample = int(2e4 * min(1, 1e4 / N)), int(6e4 * min(1, 1e4 / N))
    t0 = time.time()
    rho, chi, hist = m._qs_run(A, B, betas[j], BI, N, relax=max(relax, 8000), sample=max(sample, 20000), seed=4000 + N + j)
    _save(f"fss_{N}", **{f"rho_{j}": rho, f"chi_{j}": chi, "betas": betas, "bc": bc, "N": N})
    print(f"  N={N} beta/bc={betas[j]/bc:.2f} rho_qs={rho:.4f} chi={chi:8.1f} [{time.time()-t0:4.0f}s]")

def cmd_big(N, chunk, nreal=25):
    A, B = _nets_N(N)
    LB = float(abs(sp.linalg.eigs(B.asfptype(), k=1, return_eigenvectors=False)[0])); bc = BI['mu'] / LB
    betas = bc * np.linspace(0.45, 1.05, 9)
    P = dict(delta=BI['delta'], kap=BI['kappa'], mu=BI['mu'])
    out = np.zeros((len(betas), nreal)); t0 = time.time()
    for bj, b in enumerate(betas):
        for r in range(nreal):
            out[bj, r] = _survive(A, B, b, BI['lam'], P, BI['gamma_p'], BI['gamma_r'], seed=5000000 + 977*N + 3000*chunk + 40*bj + r, N=N)
        print(f"  N={N} beta/bc={b/bc:.2f} P_ignite={out[bj].mean():.2f} [{time.time()-t0:4.0f}s]", flush=True)
    _save(f"fss_{N}", **{f"ign_{chunk}": out, "betas_ign": betas, "bc": bc, "N": N})

def cmd_ens(reg, net, N=10000, nreal=100):
    P, lams, gp, gr = _b4_config(reg)
    lam = 0.039 if reg == "u" else 0.034
    A, B = er_sparse(N, 7, 1000 + net), er_sparse(N, 6, 2000 + net)
    av = awareness_fp(A, lam, P['delta'], tol=1e-11, itmax=60000)
    bc = theta_and_bc(A, B, av, lam, P['delta'], P['kap'], P['mu'], gp, gr, g_exponential)[1]
    betas = bc * np.linspace(0.95, 1.6, NBETA)
    surv = np.zeros((NBETA, nreal)); t0 = time.time()
    for bj, b in enumerate(betas):
        for r in range(nreal):
            surv[bj, r] = _survive(A, B, b, lam, P, gp, gr, seed=500000 + 9000*net + 100*bj + r, N=N)
        print(f"  [{reg} net{net}] beta/bc={b/bc:5.2f} surv={surv[bj].mean():.2f} [{time.time()-t0:5.0f}s]", flush=True)
    b50, lo, hi = _logistic_fit(betas, surv)
    _save("ensemble2", **{f"{reg}_bc_mmca_{net}": bc, f"{reg}_bc_mc_{net}": b50})
    print(f"  -> net{net}: ratio={b50/bc:.3f}")

def cmd_fit():
    print("finite-size scaling of the metastable structure (bistable config, beta in units of mu/Lambda_max(B))")
    for N in (2500, 5000, 10000, 20000):
        d = _load(f"fss_{N}")
        if not d: continue
        bc = float(d["bc"]); bq = d["betas"] / bc
        rhos = [float(d[f"rho_{j}"]) if f"rho_{j}" in d else np.nan for j in range(9)]
        line = f"  N={N:6d}: QS rho: " + " ".join(f"{r:.3f}" for r in rhos)
        ks = [k for k in d if k.startswith("ign_")]
        if ks:
            ign = np.concatenate([d[k] for k in sorted(ks)], axis=1).mean(1)
            line += "\n           ignite: " + " ".join(f"{p:.2f}" for p in ign)
        rr = np.array(rhos); jj = np.where(rr > 0.05)[0]
        if len(jj): line += f"\n           persistence edge in ({bq[jj[0]-1]:.2f},{bq[jj[0]]:.2f})"
        print(line)
    d = _load("ensemble2")
    for reg in ("u", "iu"):
        r = [float(d[k]) / float(d[k.replace("bc_mc", "bc_mmca")]) for k in d if k.startswith(f"{reg}_bc_mc_")]
        if r: print(f"[{reg}] extra networks n={len(r)}: MC/MMCA mean {np.mean(r):.3f} sd {np.std(r, ddof=1) if len(r)>1 else 0:.3f}")

if __name__ == "__main__":
    a = sys.argv[1:]
    if not a: print(__doc__)
    elif a[0] == "qs": cmd_qs(int(a[1]), int(a[2]))
    elif a[0] == "big": cmd_big(int(a[1]), int(a[2]))
    elif a[0] == "ens": cmd_ens(a[1], int(a[2]))
    elif a[0] == "fit": cmd_fit()
