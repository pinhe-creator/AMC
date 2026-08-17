#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase1_refine.py -- fine-grid beta_c measurement with real error bars.
Run AFTER the coarse b4u/b4iu passes are complete.  Same directory as
phase1_mc.py; reads/writes phase1_results/b4{u,iu}.npz (new keys only).

  python3 phase1_refine.py b4u  <i> <chunk>   i in 0..5, chunk in 0..3  (~8 min)
  python3 phase1_refine.py b4iu <i> <chunk>
  python3 phase1_refine.py fit                summary table with bootstrap CIs
"""
import sys, time
import numpy as np
from phase1_mc import (_b4_config, _nets, _survive, _load, _save,
                       _logistic_fit, N_BIG, NREAL_PER_CHUNK)
from panic_contagion import awareness_fp

NBETA_F = 12

def _coarse_b50(reg, i):
    d = _load(f"b4{reg}")
    chunks = [d[k] for k in d if k.startswith(f"surv_{i}_")]
    surv = np.concatenate(chunks, axis=1)
    b50, _, _ = _logistic_fit(d[f"betas_{i}"], surv)
    return b50, d

def cmd_refine(reg, i, chunk, N=N_BIG):
    P, lams, gp, gr = _b4_config(reg)
    lam = lams[i]
    b50, _ = _coarse_b50(reg, i)
    betas = b50 * np.linspace(0.90, 1.12, NBETA_F)
    A, B = _nets(N)
    t0 = time.time(); out = np.zeros((NBETA_F, NREAL_PER_CHUNK))
    for bj, b in enumerate(betas):
        for r in range(NREAL_PER_CHUNK):
            out[bj, r] = _survive(A, B, b, lam, P, gp, gr,
                                  seed=300000 + 977*i + 131*chunk*NREAL_PER_CHUNK + r, N=N)
        print(f"  beta={b:.5f}  surv={out[bj].mean():.2f}  [{time.time()-t0:5.0f}s]",
              flush=True)
    _save(f"b4{reg}", **{f"survf_{i}_{chunk}": out, f"betasf_{i}": betas})
    print(f"saved fine b4{reg}: lambda={lam} chunk={chunk}")

def cmd_fit():
    for reg in ("u", "iu"):
        d = _load(f"b4{reg}")
        if not d: continue
        P, lams, _, _ = _b4_config(reg)
        print(f"\nB4 {reg.upper()} fine-grid  (logistic fit, bootstrap 95% CI)")
        print(f"{'lambda':>8}{'bc MMCA':>10}{'bc MC':>10}{'CI lo':>9}{'CI hi':>9}"
              f"{'MC/MMCA':>9}{'n_real':>7}")
        for i in range(len(lams)):
            if f"betasf_{i}" not in d: continue
            chunks = [d[k] for k in d if k.startswith(f"survf_{i}_")]
            surv = np.concatenate(chunks, axis=1)
            betas, bc = d[f"betasf_{i}"], float(d[f"bc_{i}"])
            b50, lo, hi = _logistic_fit(betas, surv)
            print(f"{float(d[f'lam_{i}']):8.3f}{bc:10.5f}{b50:10.5f}{lo:9.5f}"
                  f"{hi:9.5f}{b50/bc:9.3f}{surv.shape[1]:7d}")

if __name__ == "__main__":
    a = sys.argv[1:]
    if not a: print(__doc__); sys.exit(0)
    if a[0] == "fit": cmd_fit()
    elif a[0] in ("b4u", "b4iu"):
        cmd_refine(a[0][2:], int(a[1]), int(a[2]) if len(a) > 2 else 0)
    else: print(__doc__)
