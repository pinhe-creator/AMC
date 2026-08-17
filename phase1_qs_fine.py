#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase1_qs_fine.py -- QS runs inside the persistence edge (0.55, 0.65) bc, to
resolve the two-peaked quasistationary distribution at coexistence.

  python3 phase1_qs_fine.py <j>     j in 0..4  (beta/bc = 0.57, 0.59, 0.61, 0.63, 0.64)
Results go to phase1_results/qs_fine.npz; make_figures.py picks them up if present.
"""
import sys, time, numpy as np
from phase1_mc import _nets, _save, _qs_run, BI, N_BIG
from panic_contagion import awareness_fp, theta_and_bc, g_exponential
FR = [0.57, 0.59, 0.61, 0.63, 0.64]
def run(j, N=N_BIG):
    A, B = _nets(N, 21, 22)
    av = awareness_fp(A, BI['lam'], BI['delta'])
    bc = theta_and_bc(A, B, av, **BI, g=g_exponential)[1]
    b = FR[j] * bc; t0 = time.time()
    m, chi, hist = _qs_run(A, B, b, BI, N, relax=30000, sample=120000, seed=600 + j)
    _save("qs_fine", **{f"rho_{j}": m, f"chi_{j}": chi, f"hist_{j}": hist, f"frac_{j}": FR[j], "bc": bc})
    print(f"  beta/bc={FR[j]:.2f}  rho_qs={m:.4f}  chi={chi:8.1f}  [{time.time()-t0:4.0f}s]")
if __name__ == "__main__":
    run(int(sys.argv[1]))
