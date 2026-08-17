#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase2_extra.py -- v2 revision extras.  Same directory as phase1_mc.py.

  python3 phase2_extra.py b4u_extra <j> <chunk>   4 extra U-regime lambdas
                                                  (j in 0..3, chunk 0..3, 25 real.)
                                                  -> phase1_results/b4u.npz keys lam_6..lam_9
                                                  (picked up by phase1_refine / make_figures)
  python3 phase2_extra.py ensemble <reg> <net>    threshold at the regime's extremum
                                                  lambda on network realisation net (1..3),
                                                  100 real. -> phase2_results/ensemble.npz
  python3 phase2_extra.py cp_bist <chunk>         200-seed ignition + QS on a
                                                  core-periphery exposure layer
                                                  (p_ratio=8) at the microfounded
                                                  bistable config, chunk 0..3
  python3 phase2_extra.py fit                     summaries
"""
import sys, time, numpy as np
import phase2_config                                # patches BI, RES -> phase2_results
import phase1_mc as m
from phase1_mc import (_b4_config, _nets, _survive, _save, _load, _logistic_fit,
                       N_BIG, NREAL_PER_CHUNK, NBETA)
from panic_contagion import (er_sparse, core_periphery, awareness_fp, theta_and_bc,
                             g_exponential)

EXTRA_LAMS_U = [0.030, 0.045, 0.070, 0.120]         # fill the gap between 0.055 and 0.3

def cmd_b4u_extra(j, chunk, N=N_BIG):
    P, lams, gp, gr = _b4_config("u")
    lam = EXTRA_LAMS_U[j]; i = 6 + j
    A, B = _nets(N)
    av = awareness_fp(A, lam, P['delta'], tol=1e-11, itmax=60000)
    bc = theta_and_bc(A, B, av, lam, P['delta'], P['kap'], P['mu'], gp, gr, g_exponential)[1]
    betas = bc * np.linspace(0.9, 1.9, NBETA)
    out = np.zeros((NBETA, NREAL_PER_CHUNK)); t0 = time.time()
    for bj, b in enumerate(betas):
        for r in range(NREAL_PER_CHUNK):
            out[bj, r] = _survive(A, B, b, lam, P, gp, gr,
                                  seed=400000 + 977*i + 131*chunk*NREAL_PER_CHUNK + r, N=N)
        print(f"  lam={lam} beta/bc={b/bc:5.2f} surv={out[bj].mean():.2f} [{time.time()-t0:5.0f}s]", flush=True)
    m.RES = "phase1_results"                          # these belong with the v1 U-regime data
    _save("b4u", **{f"surv_{i}_{chunk}": out, f"betas_{i}": betas, f"bc_{i}": bc, f"lam_{i}": lam})
    m.RES = "phase2_results"

def cmd_ensemble(reg, net, N=N_BIG, nreal=100):
    P, lams, gp, gr = _b4_config(reg)
    lam = 0.039 if reg == "u" else 0.034                 # extremum lambda of each regime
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
    _save("ensemble", **{f"{reg}_bc_mmca_{net}": bc, f"{reg}_bc_mc_{net}": b50, f"{reg}_ci_{net}": [lo, hi]})
    print(f"  -> net{net}: bc_MMCA={bc:.5f}  bc_MC={b50:.5f}  ratio={b50/bc:.3f}")

def cmd_cp_bist(chunk, N=N_BIG, p_ratio=8.0, nreal=25):
    BI = m.BI
    A = er_sparse(N, 7, 21)
    out = core_periphery(N, 6.0, frac_core=0.10, p_ratio=p_ratio, seed=3)
    B = out[0] if isinstance(out, tuple) else out
    av = awareness_fp(A, BI['lam'], BI['delta'])
    bc = theta_and_bc(A, B, av, **BI, g=g_exponential)[1]
    P = dict(delta=BI['delta'], kap=BI['kappa'], mu=BI['mu'])
    betas = bc * np.linspace(0.45, 1.05, 13)
    ign = np.zeros((len(betas), nreal)); t0 = time.time()
    for bj, b in enumerate(betas):
        for r in range(nreal):
            ign[bj, r] = _survive(A, B, b, BI['lam'], P, BI['gamma_p'], BI['gamma_r'],
                                  seed=600000 + 3000*chunk + 40*bj + r, N=N)
        print(f"  [cp p={p_ratio:.0f}] beta/bc={b/bc:5.2f}  P_ignite={ign[bj].mean():.2f} [{time.time()-t0:4.0f}s]", flush=True)
    _save("cp_bist", **{f"ign_{chunk}": ign, "betas": betas, "bc": bc, "p_ratio": p_ratio})
    if chunk == 0:                                    # one QS sweep is enough
        for jj, f in enumerate(np.linspace(0.45, 1.05, 7)):
            mQ, chi, hist = m._qs_run(A, B, f*bc, BI, N, relax=15000, sample=40000, seed=700 + jj)
            _save("cp_bist", **{f"qs_rho_{jj}": mQ, f"qs_frac_{jj}": f})
            print(f"  [cp QS] beta/bc={f:.2f} rho_qs={mQ:.4f}", flush=True)

def cmd_fit():
    d = _load("ensemble")
    for reg in ("u", "iu"):
        vals = [(int(k.split("_")[-1]), float(d[k])) for k in d if k.startswith(f"{reg}_bc_mc_")]
        if vals:
            r = np.array([v / float(d[f"{reg}_bc_mmca_{n}"]) for n, v in vals])
            print(f"[{reg}] MC/MMCA over {len(vals)} network realisations: mean {r.mean():.3f}, sd {r.std(ddof=1) if len(r)>1 else 0:.3f}")
    d = _load("cp_bist")
    if d:
        ign = np.concatenate([d[k] for k in sorted(d) if k.startswith("ign_")], axis=1)
        y = ign.mean(1); bq = d["betas"] / float(d["bc"])
        print(f"[core-periphery p_ratio={float(d['p_ratio']):.0f}] MMCA bc={float(d['bc']):.5f}")
        for b, yy in zip(bq, y): print(f"   {b:5.2f}  P_ignite={yy:.2f}")
        qs = sorted([(float(d[f"qs_frac_{j}"]), float(d[f"qs_rho_{j}"])) for j in range(7) if f"qs_rho_{j}" in d])
        for f, r in qs: print(f"   QS {f:5.2f}  rho={r:.4f}")

if __name__ == "__main__":
    a = sys.argv[1:]
    if not a: print(__doc__)
    elif a[0] == "b4u_extra": cmd_b4u_extra(int(a[1]), int(a[2]) if len(a) > 2 else 0)
    elif a[0] == "ensemble": cmd_ensemble(a[1], int(a[2]))
    elif a[0] == "cp_bist": cmd_cp_bist(int(a[1]))
    elif a[0] == "fit": cmd_fit()
    else: print(__doc__)
