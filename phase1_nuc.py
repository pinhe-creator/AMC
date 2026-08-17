#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase1_nuc.py -- two controls that pin down the nucleation picture.

  python3 phase1_nuc.py k0  <chunk>   kappa=0 twin of the bistable config,
                                      single-seed onset (chunk 0..4, 100 real.)
  python3 phase1_nuc.py big <chunk>   bistable config, 200-seed (2%) ignition
                                      in the metastable band 0.45..0.95 bc
                                      (chunk 0..3, 25 real.)
  python3 phase1_nuc.py fit
Same directory as phase1_mc.py / phase1_dual2.py.
"""
import sys, time
import numpy as np
from phase1_mc import _nets, _load, _save, _survive, BI, N_BIG
import phase1_dual2 as D2
from phase1_dual2 import _survive_seed1
from panic_contagion import awareness_fp, theta_and_bc, g_exponential

BI0 = dict(BI)
K0  = dict(BI0); K0['kappa'] = 0.0
G_K0  = np.linspace(0.50, 1.60, 12)
G_BIG = np.linspace(0.45, 0.95, 11)

def cmd_k0(chunk, N=N_BIG, nreal=100):
    D2.BI.clear(); D2.BI.update(K0)
    A, B = _nets(N, 21, 22)
    av = awareness_fp(A, K0['lam'], K0['delta'])
    bc = theta_and_bc(A, B, av, **K0, g=g_exponential)[1]
    betas = bc * G_K0; out = np.zeros((len(betas), nreal)); t0 = time.time()
    for bj, b in enumerate(betas):
        for r in range(nreal):
            out[bj, r] = _survive_seed1(A, B, b, N, seed=950000+7000*chunk+50*bj+r)
        print(f"  [k0]  beta/bc={b/bc:5.2f}  P_inv={out[bj].mean():.3f}  [{time.time()-t0:4.0f}s]", flush=True)
    _save("nuc_k0", **{f"surv_{chunk}": out, "betas": betas, "bc": bc})

def cmd_big(chunk, N=N_BIG, nreal=25):
    A, B = _nets(N, 21, 22)
    av = awareness_fp(A, BI0['lam'], BI0['delta'])
    bc = theta_and_bc(A, B, av, **BI0, g=g_exponential)[1]
    betas = bc * G_BIG; out = np.zeros((len(betas), nreal)); t0 = time.time()
    P = dict(delta=BI0['delta'], kap=BI0['kappa'], mu=BI0['mu'])
    for bj, b in enumerate(betas):
        for r in range(nreal):
            out[bj, r] = _survive(A, B, b, BI0['lam'], P, BI0['gamma_p'], BI0['gamma_r'],
                                  seed=970000+3000*chunk+40*bj+r, N=N)
        print(f"  [big] beta/bc={b/bc:5.2f}  P_ignite={out[bj].mean():.2f}  [{time.time()-t0:4.0f}s]", flush=True)
    _save("nuc_big", **{f"surv_{chunk}": out, "betas": betas, "bc": bc})

def cmd_fit():
    for name, lab in (("nuc_k0", "kappa=0 twin, single seed"), ("nuc_big", "bistable, 200-seed ignition")):
        d = _load(name)
        if not d: continue
        surv = np.concatenate([d[k] for k in sorted(d) if k.startswith("surv_")], axis=1)
        betas, bc = d["betas"], float(d["bc"]); y = surv.mean(1)
        se = np.sqrt(y*(1-y)/surv.shape[1])
        print(f"\n[{lab}]  MMCA beta_c={bc:.5f}   n={surv.shape[1]} per point")
        for b, yy, s in zip(betas, y, se): print(f"  {b/bc:5.2f}   {yy:.3f}  +-{s:.3f}")
        idx = [i for i in range(len(y)-1) if y[i] > 2*max(se[i],1e-9) and y[i+1] > 0]
        if idx: print(f"  -> onset ~ {betas[idx[0]]/bc:.2f} bc")
    q = _load("qs")
    if q and all(f"rho_{j}" in q for j in range(12)):
        rhos = np.array([float(q[f"rho_{j}"]) for j in range(12)]); bq = q["betas"]/float(q["bc"])
        j = int(np.argmax(rhos > 0.05)); print(f"\n[QS persistence edge] beta_sn in ({bq[j-1]:.2f}, {bq[j]:.2f}) bc")

if __name__ == "__main__":
    a = sys.argv[1:]
    if not a: print(__doc__)
    elif a[0] == "fit": cmd_fit()
    elif a[0] == "k0":  cmd_k0(int(a[1]))
    elif a[0] == "big": cmd_big(int(a[1]))
