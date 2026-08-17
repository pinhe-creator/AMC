#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase1_onset.py -- single-seed invasion ONSET, bistable vs control config.

  python3 phase1_onset.py bi   <chunk>   bistable config, chunk 0..4 (100 real. each, ~1 min)
  python3 phase1_onset.py ctrl <chunk>   control (base) config,  chunk 0..4
  python3 phase1_onset.py fit
"""
import sys, time
import numpy as np
from phase1_mc import _nets, _load, _save, BI, N_BIG
from phase1_dual2 import _survive_seed1
import phase1_dual2 as D2
from panic_contagion import awareness_fp, theta_and_bc, g_exponential

BI_ORIG = dict(BI)   # snapshot before any mutation
CTRL = dict(lam=0.35, delta=0.5, kappa=0.4, mu=0.4, gamma_p=0.4, gamma_r=3.0)
GRID = {"bi":   np.linspace(0.50, 1.10, 13),     # dense around the onset
        "ctrl": np.linspace(0.80, 2.40, 13)}
NREAL = 100

def _set(cfg):
    D2.BI.clear(); D2.BI.update(cfg)

def cmd_run(which, chunk, N=N_BIG):
    cfg = dict(BI_ORIG) if which == "bi" else dict(CTRL)
    _set(cfg)
    A, B = _nets(N, 21, 22)
    av = awareness_fp(A, cfg['lam'], cfg['delta'])
    bc = theta_and_bc(A, B, av, **cfg, g=g_exponential)[1]
    betas = bc * GRID[which]
    out = np.zeros((len(betas), NREAL)); t0 = time.time()
    for bj, b in enumerate(betas):
        for r in range(NREAL):
            out[bj, r] = _survive_seed1(A, B, b, N, seed=900000+7000*chunk+50*bj+r)
        print(f"  [{which}] beta/bc={b/bc:5.2f}  P_inv={out[bj].mean():.3f}  [{time.time()-t0:5.0f}s]", flush=True)
    _save(f"onset_{which}", **{f"surv_{chunk}": out, "betas": betas, "bc": bc})

def cmd_fit():
    for which in ("bi", "ctrl"):
        d = _load(f"onset_{which}")
        if not d: continue
        surv = np.concatenate([d[k] for k in sorted(d) if k.startswith("surv_")], axis=1)
        betas, bc = d["betas"], float(d["bc"]); y = surv.mean(1)
        se = np.sqrt(y*(1-y)/surv.shape[1])
        print(f"\n[{which}]  MMCA beta_c={bc:.5f}   n={surv.shape[1]} per point")
        print(" beta/bc   P_inv    +-SE")
        for b, yy, s in zip(betas, y, se): print(f"  {b/bc:5.2f}   {yy:.3f}   {s:.3f}")
        # onset = first beta with P_inv > 2 SE and next point also > 0
        idx = [i for i in range(len(y)-1) if y[i] > 2*max(se[i],1e-9) and y[i+1] > 0]
        if idx: print(f"  -> onset ~ {betas[idx[0]]/bc:.2f} bc")

if __name__ == "__main__":
    a = sys.argv[1:]
    if not a: print(__doc__)
    elif a[0] == "fit": cmd_fit()
    else: cmd_run(a[0], int(a[1]))
