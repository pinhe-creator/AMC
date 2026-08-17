#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase3_bridge.py -- bistability INSIDE the overlap band (a^0 > 0).

Set the environment variable LAMFAC to choose lambda / lambda_c^A
(default 1.3; results go to phase3_results/ for 1.3 and to
phase3_results_<LAMFAC>/ otherwise), e.g.
    LAMFAC=1.1 python3 phase3_bridge.py qs 0

Same as the microfounded bistable configuration but with
lambda = 1.3 * lambda_c^A (so background awareness is present and the
linear threshold now depends on gamma_r, gamma_p, kappa).  Runs a coarse
QS sweep and a 2%-seed ignition scan; results -> phase3_results/.

  python3 phase3_bridge.py qs  <j>      j in 0..12 (~1.5 min each)
  python3 phase3_bridge.py big <chunk>  chunk 0..3 (25 real. x 13 betas, ~7 min)
  python3 phase3_bridge.py onset bi <chunk>   single-seed onset, kappa=1  (chunk 0..4, 100 real., ~2 min)
  python3 phase3_bridge.py onset k0 <chunk>   single-seed onset, kappa=0 twin
  python3 phase3_bridge.py fit
"""
import sys, os, time, numpy as np
import scipy.sparse as sp
import phase2_config                       # microfounded gamma_p, gamma_r
import phase1_mc as m
LAMFAC = float(os.environ.get("LAMFAC", "1.3"))          # lambda = LAMFAC * lambda_c^A
from phase1_mc import _nets, _save, _load, _survive
from panic_contagion import awareness_fp, theta_and_bc, g_exponential

m.RES = "phase3_results" if abs(LAMFAC-1.3)<1e-9 else f"phase3_results_{LAMFAC:g}"
os.makedirs(m.RES, exist_ok=True)
BIb = dict(m.BI)                            # gamma_p=0.30, gamma_r=23.3, delta=.5, kappa=1, mu=.1

def _setup(N=m.N_BIG):
    A, B = _nets(N, 21, 22)
    LamA = float(abs(sp.linalg.eigs(A.asfptype(), k=1, return_eigenvectors=False)[0]))
    LamB = float(abs(sp.linalg.eigs(B.asfptype(), k=1, return_eigenvectors=False)[0]))
    lam = LAMFAC * BIb['delta'] / LamA
    cfg = dict(BIb); cfg['lam'] = lam
    av = awareness_fp(A, lam, cfg['delta'], tol=1e-11, itmax=60000)
    bc = theta_and_bc(A, B, av, **cfg, g=g_exponential)[1]
    b0 = cfg['mu'] / LamB                       # no-awareness threshold mu/Lambda_max(B)
    return A, B, cfg, bc, float(av.mean()), b0

def cmd_qs(j, N=m.N_BIG):
    A, B, cfg, bc, a0, b0 = _setup(N)
    betas = b0 * np.linspace(0.40, 1.60, 13)          # scaled by mu/Lambda_max(B)
    t0 = time.time()
    rho, chi, hist = m._qs_run(A, B, betas[j], cfg, N, relax=20000, sample=60000, seed=900 + j)
    # MC awareness density at this beta (endemic start, long run) -- is the awareness layer supercritical in MC?
    from panic_contagion import mc_run
    P = cfg
    _, (aw, inf) = mc_run(A, B, betas[j], P['lam'], P['delta'], P['kappa'], P['mu'], P['gamma_p'], P['gamma_r'],
                          g_exponential, T=3000, burn=2500, seed=1234 + j, init_frac=0.3)
    _save("bridge", **{f"rho_{j}": rho, f"chi_{j}": chi, f"hist_{j}": hist, f"aw_{j}": float(aw.mean()), f"inf_{j}": float(inf.mean()),
                       "betas": betas, "bc": bc, "b0": b0, "lam": cfg['lam'], "a0": a0})
    print(f"  lam={cfg['lam']:.4f}  a0(MMCA)={a0:.3f}  bc(MMCA)={bc:.5f}  b0=mu/LamB={b0:.5f}  beta/b0={betas[j]/b0:.2f}"
          f"  rho_qs={rho:.4f}  MC aw={aw.mean():.3f} inf={inf.mean():.3f}  [{time.time()-t0:4.0f}s]")

def cmd_big(chunk, N=m.N_BIG, nreal=25):
    A, B, cfg, bc, a0, b0 = _setup(N)
    betas = b0 * np.linspace(0.40, 1.60, 13)
    P = dict(delta=cfg['delta'], kap=cfg['kappa'], mu=cfg['mu'])
    out = np.zeros((len(betas), nreal)); t0 = time.time()
    for bj, b in enumerate(betas):
        for r in range(nreal):
            out[bj, r] = _survive(A, B, b, cfg['lam'], P, cfg['gamma_p'], cfg['gamma_r'],
                                  seed=990000 + 3000*chunk + 40*bj + r, N=N)
        print(f"  beta/b0={b/b0:5.2f}  P_ignite={out[bj].mean():.2f} [{time.time()-t0:4.0f}s]", flush=True)
    _save("bridge", **{f"ign_{chunk}": out, "betas_ign": betas, "bc": bc, "b0": b0, "lam": cfg['lam'], "a0": a0})

def cmd_onset(which, chunk, N=m.N_BIG, nreal=100):
    """single-seed invasion onset at the bridge lambda: which = 'bi' (kappa=1) or 'k0' (kappa=0 twin)."""
    import phase1_dual2 as D2
    A, B, cfg, bc, a0, b0 = _setup(N)
    c = dict(cfg)
    if which == "k0": c['kappa'] = 0.0
    D2.BI.clear(); D2.BI.update(c)
    betas = b0 * np.linspace(0.40, 1.30, 10)
    out = np.zeros((len(betas), nreal)); t0 = time.time()
    for bj, b in enumerate(betas):
        for r in range(nreal):
            out[bj, r] = D2._survive_seed1(A, B, b, N, seed=995000 + 7000*chunk + 50*bj + r)
        print(f"  [{which}] beta/b0={b/b0:5.2f}  P_inv={out[bj].mean():.3f} [{time.time()-t0:4.0f}s]", flush=True)
    _save("bridge", **{f"ons_{which}_{chunk}": out, "betas_ons": betas, "b0": b0})

def cmd_fit():
    d = _load("bridge"); bc = float(d["bc"]); b0 = float(d["b0"])
    print(f"lambda = {float(d['lam']):.4f} = {LAMFAC:g} lambda_c^A ;  a0(MMCA) = {float(d['a0']):.3f}")
    print(f"MMCA beta_c = {bc:.5f}   no-awareness threshold b0 = mu/LamB = {b0:.5f}   (bc/b0 = {bc/b0:.2f})")
    if "betas" in d:
        print(" QS:   beta/b0   rho_qs    MC aw    MC inf")
        for j in range(13):
            if f"rho_{j}" in d:
                print(f"        {d['betas'][j]/b0:5.2f}   {float(d[f'rho_{j}']):.4f}   {float(d[f'aw_{j}']):.3f}   {float(d[f'inf_{j}']):.3f}")
    for which in ("bi", "k0"):
        ks = [k for k in d if k.startswith(f"ons_{which}_")]
        if ks:
            on = np.concatenate([d[k] for k in sorted(ks)], axis=1); y = on.mean(1); se = np.sqrt(y*(1-y)/on.shape[1])
            print(f" single-seed invasion ({'kappa=1' if which=='bi' else 'kappa=0 twin'}, n={on.shape[1]}):   beta/b0   P_inv  +-SE")
            for b, yy, ss in zip(d["betas_ons"] / b0, y, se): print(f"        {b:5.2f}   {yy:.3f}  {ss:.3f}")
    ks = [k for k in d if k.startswith("ign_")]
    if ks:
        ign = np.concatenate([d[k] for k in sorted(ks)], axis=1); y = ign.mean(1)
        print(" ignition (2% seed):   beta/b0   P")
        for b, yy in zip(d["betas_ign"] / b0, y): print(f"        {b:5.2f}   {yy:.2f}")

if __name__ == "__main__":
    a = sys.argv[1:]
    if not a: print(__doc__)
    elif a[0] == "qs": cmd_qs(int(a[1]))
    elif a[0] == "big": cmd_big(int(a[1]))
    elif a[0] == "onset": cmd_onset(a[1], int(a[2]))
    elif a[0] == "fit": cmd_fit()
