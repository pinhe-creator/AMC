#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase1_dual2.py -- TRUE invasion threshold at the bistable config.
Uses a single-node seed (n_seed=1) so that the test probes invasion,
not persistence.  Same directory as phase1_mc.py.

  python3 phase1_dual2.py <chunk>    chunk in 0..3, 25 realisations x 14 betas
  python3 phase1_dual2.py fit        assemble survival curve + hysteresis window
"""
import sys, time
import numpy as np
from phase1_mc import _nets, _load, _save, _logistic_fit, BI, N_BIG
from panic_contagion import awareness_fp, theta_and_bc, g_exponential

NB, NREAL = 14, 25

def _survive_seed1(A, B, beta, N, seed, T=3000):
    """Single-seed invasion realisation (independent MC, same rules as mc_run)."""
    rng = np.random.default_rng(seed)
    kB = np.maximum(np.asarray(B.sum(1)).ravel(), 1)
    lam, delta, kappa, mu, gp, gr = (BI['lam'], BI['delta'], BI['kappa'],
                                     BI['mu'], BI['gamma_p'], BI['gamma_r'])
    aw = np.zeros(N, bool)
    inf = np.zeros(N, bool); inf[rng.integers(N)] = True
    l1 = np.log(1 - lam)
    for t in range(T):
        nA = A @ aw.astype(float)
        p_stayU = np.exp(l1 * nA) * np.where(inf, 1 - kappa, 1.0)
        u = rng.random(N)
        aw2 = np.where(aw, u > delta, u > p_stayU)
        nI = B @ inf.astype(float)
        b = np.where(aw2, gp * beta, beta)
        p_esc = np.exp(np.log(np.maximum(1e-300, 1 - b)) * nI)
        Phi = (B @ aw2.astype(float)) / kB
        rec = np.where(aw2, mu * g_exponential(gr * Phi), mu)
        u2 = rng.random(N)
        inf = np.where(inf, u2 > rec, u2 > p_esc); aw = aw2
        n = inf.sum()
        if n == 0: return 0.0
        if n > 0.05 * N: return 1.0          # escaped -> counts as invasion
    return float(inf.mean() > 5e-3)

def cmd_run(chunk, N=N_BIG):
    A, B = _nets(N, 21, 22)
    av = awareness_fp(A, BI['lam'], BI['delta'])
    bc = theta_and_bc(A, B, av, **BI, g=g_exponential)[1]
    betas = bc * np.linspace(0.45, 1.75, NB)
    out = np.zeros((NB, NREAL)); t0 = time.time()
    for bj, b in enumerate(betas):
        for r in range(NREAL):
            out[bj, r] = _survive_seed1(A, B, b, N, seed=800000 + 1000*chunk + 40*bj + r)
        print(f"  beta/bc={b/bc:5.2f}  invasion={out[bj].mean():.2f}  [{time.time()-t0:5.0f}s]",
              flush=True)
    _save("dual2", **{f"surv_{chunk}": out, "betas": betas, "bc": bc})

def cmd_fit():
    d = _load("dual2")
    surv = np.concatenate([d[k] for k in sorted(d) if k.startswith("surv_")], axis=1)
    betas, bc = d["betas"], float(d["bc"])
    y = surv.mean(1)
    print("beta/bc   P(invasion)   n")
    for b, yy in zip(betas, y): print(f" {b/bc:5.2f}      {yy:.3f}      {surv.shape[1]}")
    b50, lo, hi = _logistic_fit(betas, surv)
    q = _load("qs")
    chis = np.array([float(q[f"chi_{j}"]) for j in range(12)])
    bq = q["betas"]
    # persistence edge: last QS point before the prevalence jump (rho_qs < 0.05)
    rhos = np.array([float(q[f"rho_{j}"]) for j in range(12)])
    jjump = int(np.argmax(rhos > 0.05))
    b_sn_lo, b_sn_hi = bq[jjump-1], bq[jjump]
    print(f"\nMMCA linear threshold      beta_c  = {bc:.5f}")
    print(f"MC invasion (single seed)  beta_inv= {b50:.5f}  [{lo:.5f},{hi:.5f}]  = {b50/bc:.3f} bc")
    print(f"MC persistence (QS jump)   beta_sn in ({b_sn_lo:.5f}, {b_sn_hi:.5f}) = ({b_sn_lo/bc:.2f},{b_sn_hi/bc:.2f}) bc")
    print(f"-> hysteresis window width ~ {(b50 - 0.5*(b_sn_lo+b_sn_hi))/bc:.2f} bc")

if __name__ == "__main__":
    a = sys.argv[1:]
    if not a: print(__doc__)
    elif a[0] == "fit": cmd_fit()
    else: cmd_run(int(a[0]))
