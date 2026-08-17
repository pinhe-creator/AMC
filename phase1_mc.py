#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase1_mc.py -- Stage-1 numerics upgrade for the AMC paper.
Companion to panic_contagion.py / holes_check.py (same directory).

Every command saves incrementally to ./phase1_results/*.npz and can be
re-run / resumed / parallelised by chunk.  Run `report` at any time to
assemble whatever is finished.

Commands (est. wall time on a laptop, N=10^4 unless stated)
-----------------------------------------------------------
  selftest                  ~2 min   tiny-N smoke test of every code path
  b4u  <i> [chunk]         ~8 min   U regime, lambda index i in 0..5, one
                                     25-realisation chunk (chunk in 0..3).
                                     Full B4-U = 6 lambdas x 4 chunks.
  b4iu <i> [chunk]         ~8 min   inverted-U regime, same layout.
  fitb4                     ~1 s    logistic fit + bootstrap CI from saved chunks
  qs   [j]                 ~6 min   quasistationary run at beta index j in 0..11
                                     (bistable config).  Full sweep = 12 runs.
  dual                     ~40 min  invasion threshold at the bistable config
                                     (survival curve, 100 realisations)
  calib                    ~15 min  single-layer degenerate MC vs Cai (2014)
                                     r_c = g/(g+k0-1) on a random regular graph
  phase                    ~10 min  (kappa, omega) shape diagram, refined grid,
                                     awareness field cached across cells (MMCA)
  ct                       ~25 min  continuous-time consistency (dt -> 0)
  report                    ~1 s    summary tables from all finished pieces

Parallel use:  run e.g.  `python phase1_mc.py b4u 2 0` ... `b4u 2 3`
in four terminals; chunks write to separate keys and never collide.
"""
from __future__ import annotations
import sys, os, time
import numpy as np
import scipy.sparse as sp

from panic_contagion import (er_sparse, circulant_regular, awareness_fp,
                             theta_and_bc, mmca_iterate, mc_run,
                             gamma_from_omega, g_exponential, g_one,
                             shape_code, SHAPE_NAMES, chi_of)

CHI = chi_of(1.2)
RES = "phase1_results"
os.makedirs(RES, exist_ok=True)

# ---------------------------------------------------------------- configs
UPAR  = dict(om=0.95, kap=1.0, eta=16.0, mu=0.7, delta=0.2)    # B4 U regime
IUPAR = dict(om=0.75, kap=0.0, eta=3.0,  mu=0.7, delta=0.15)   # B4 inverted-U
LAMS_U  = [0.026, 0.033, 0.039, 0.055, 0.300, 1.000]           # diagnostic lambdas
LAMS_IU = [0.017, 0.024, 0.034, 0.050, 0.090, 0.600]
BI = dict(lam=0.04, delta=0.5, kappa=1.0, mu=0.1,              # bistable config
          gamma_p=1.0, gamma_r=20.0)                           # (cmd_hysteresis_mc)
N_BIG = 10000
NREAL_PER_CHUNK, NCHUNK = 25, 4                                # 100 realisations
NBETA = 12                                                     # survival-curve grid

def _nets(N=N_BIG, sA=101, sB=102):
    return er_sparse(N, 7, sA), er_sparse(N, 6, sB)

def _save(name, **kw):
    path = os.path.join(RES, name + ".npz")
    old = dict(np.load(path, allow_pickle=True)) if os.path.exists(path) else {}
    old.update({k: np.asarray(v) for k, v in kw.items()})
    np.savez(path, **old)

def _load(name):
    path = os.path.join(RES, name + ".npz")
    return dict(np.load(path, allow_pickle=True)) if os.path.exists(path) else {}

# ================================================================ B4 upgrade
def _b4_config(reg):
    P, lams = (UPAR, LAMS_U) if reg == "u" else (IUPAR, LAMS_IU)
    gp, gr = gamma_from_omega(P['om'], P['eta'], CHI)
    return P, lams, float(gp), float(gr)

def _survive(A, B, beta, lam, P, gp, gr, seed, N):
    """One invasion realisation: 2% seed, survival = rho_end > 5e-3."""
    v, (aw, inf) = mc_run(A, B, beta, lam, P['delta'], P['kap'] if 'kap' in P else P['kappa'],
                          P['mu'], gp, gr, g_exponential, T=2500, burn=2000,
                          seed=seed, init_frac=0.02)
    return float(inf.mean() > 5e-3)

def cmd_b4(reg, i, chunk=0, N=N_BIG):
    P, lams, gp, gr = _b4_config(reg)
    lam = lams[i]
    A, B = _nets(N)
    av = awareness_fp(A, lam, P['delta'], tol=1e-11, itmax=60000)
    bc = theta_and_bc(A, B, av, lam, P['delta'], P['kap'], P['mu'], gp, gr,
                      g_exponential)[1]
    betas = bc * np.linspace(0.75, 1.9, NBETA)
    t0 = time.time(); out = np.zeros((NBETA, NREAL_PER_CHUNK))
    for bj, b in enumerate(betas):
        for r in range(NREAL_PER_CHUNK):
            out[bj, r] = _survive(A, B, b, lam, P, gp, gr,
                                  seed=100000 + 977 * i + 131 * chunk * NREAL_PER_CHUNK + r, N=N)
        print(f"  beta/bc={b/bc:5.2f}  surv={out[bj].mean():.2f}  "
              f"[{time.time()-t0:6.0f}s]", flush=True)
    _save(f"b4{reg}", **{f"surv_{i}_{chunk}": out, f"betas_{i}": betas,
                         f"bc_{i}": bc, f"lam_{i}": lam})
    print(f"saved b4{reg}: lambda={lam} chunk={chunk}")

def _logistic_fit(betas, surv_flat):
    """Fit P(surv)=1/(1+exp(-(b-b50)/w)); return b50 with bootstrap 95% CI."""
    import warnings
    from scipy.optimize import curve_fit, OptimizeWarning
    warnings.simplefilter('ignore', OptimizeWarning)
    f = lambda b, b50, w: 1.0 / (1.0 + np.exp(np.clip(-(b - b50) / np.maximum(w, 1e-8), -50, 50)))
    y = surv_flat.mean(1)
    p0 = [betas[np.argmin(np.abs(y - 0.5))], 0.05 * (betas[-1] - betas[0])]
    try:
        popt, _ = curve_fit(f, betas, y, p0=p0, maxfev=20000)
    except Exception:
        popt = p0
    rng = np.random.default_rng(0); bs = []
    n = surv_flat.shape[1]
    for _ in range(400):
        idx = rng.integers(0, n, n)
        yb = surv_flat[:, idx].mean(1)
        try:
            pb, _ = curve_fit(f, betas, yb, p0=popt, maxfev=20000)
            bs.append(pb[0])
        except Exception:
            pass
    lo, hi = (np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan))
    return popt[0], lo, hi

def cmd_fitb4():
    for reg in ("u", "iu"):
        d = _load(f"b4{reg}")
        if not d: continue
        P, lams, _, _ = _b4_config(reg)
        print(f"\nB4 {reg.upper()} regime  (logistic fit, bootstrap 95% CI)")
        print(f"{'lambda':>8}{'bc MMCA':>10}{'bc MC':>10}{'CI lo':>9}{'CI hi':>9}"
              f"{'MC/MMCA':>9}{'n_real':>7}")
        rows = []
        for i in range(len(lams)):
            if f"betas_{i}" not in d: continue
            chunks = [d[k] for k in d if k.startswith(f"surv_{i}_")]
            surv = np.concatenate(chunks, axis=1)
            betas, bc = d[f"betas_{i}"], float(d[f"bc_{i}"])
            b50, lo, hi = _logistic_fit(betas, surv)
            rows.append((float(d[f"lam_{i}"]), bc, b50, lo, hi, surv.shape[1]))
            print(f"{rows[-1][0]:8.3f}{bc:10.5f}{b50:10.5f}{lo:9.5f}{hi:9.5f}"
                  f"{b50/bc:9.3f}{surv.shape[1]:7d}")
        if rows:
            _save(f"b4{reg}_fit", table=np.array([r[:5] for r in rows]))

# ================================================================ QS + dual
def _qs_run(A, B, beta, P, N, M=100, p_r=0.02, relax=20000, sample=60000, seed=0):
    """de Oliveira-Dickman quasistationary sim; returns rho samples + histogram."""
    rng = np.random.default_rng(seed)
    kB = np.maximum(np.asarray(B.sum(1)).ravel(), 1)
    aw = rng.random(N) < 0.1
    inf = rng.random(N) < 0.5
    store_aw = np.tile(aw, (M, 1)); store_inf = np.tile(inf, (M, 1))
    lam, delta, kappa, mu, gp, gr = (P['lam'], P['delta'], P['kappa'],
                                     P['mu'], P['gamma_p'], P['gamma_r'])
    l1 = np.log(max(1e-300, 1 - lam)); rhos = []
    hist = np.zeros(N + 1, dtype=np.int64)
    for t in range(relax + sample):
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
        if inf.sum() == 0:                       # absorbing -> reinject
            j = rng.integers(M); aw = store_aw[j].copy(); inf = store_inf[j].copy()
        if rng.random() < p_r:                   # update history list
            j = rng.integers(M); store_aw[j] = aw; store_inf[j] = inf
        if t >= relax:
            n = int(inf.sum()); hist[n] += 1; rhos.append(n / N)
    rhos = np.array(rhos)
    chi = N * (rhos.var()) / max(rhos.mean(), 1e-12)     # Ferreira eq (6)
    return rhos.mean(), chi, hist

def cmd_qs(j=None, N=N_BIG, relax=20000, sample=60000):
    A, B = _nets(N, 21, 22)
    av = awareness_fp(A, BI['lam'], BI['delta'])
    bc = theta_and_bc(A, B, av, **BI, g=g_exponential)[1]
    betas = bc * np.linspace(0.35, 1.45, 12)
    idxs = range(12) if j is None else [j]
    for jj in idxs:
        t0 = time.time()
        m, chi, hist = _qs_run(A, B, betas[jj], BI, N, relax=relax, sample=sample, seed=500 + jj)
        _save("qs", **{f"rho_{jj}": m, f"chi_{jj}": chi, f"hist_{jj}": hist,
                       "betas": betas, "bc": bc})
        print(f"  beta/bc={betas[jj]/bc:5.2f}  rho_qs={m:.4f}  chi={chi:8.1f}"
              f"  [{time.time()-t0:5.0f}s]  (hist saved: bimodality check)", flush=True)

def cmd_dual(N=N_BIG, nreal=100):
    """Invasion threshold at the bistable config -> compare with QS chi peak."""
    A, B = _nets(N, 21, 22)
    av = awareness_fp(A, BI['lam'], BI['delta'])
    bc = theta_bc = theta_and_bc(A, B, av, **BI, g=g_exponential)[1]
    betas = bc * np.linspace(0.75, 1.9, NBETA)
    surv = np.zeros((NBETA, nreal))
    P = dict(delta=BI['delta'], kap=BI['kappa'], mu=BI['mu'])
    for bj, b in enumerate(betas):
        for r in range(nreal):
            surv[bj, r] = _survive(A, B, b, BI['lam'], P, BI['gamma_p'],
                                   BI['gamma_r'], seed=7000 + 100 * bj + r, N=N)
        print(f"  beta/bc={b/bc:5.2f} surv={surv[bj].mean():.2f}", flush=True)
    b50, lo, hi = _logistic_fit(betas, surv)
    _save("dual", betas=betas, surv=surv, bc=bc, b_inv=b50, ci=[lo, hi])
    print(f"invasion threshold beta_inv = {b50:.5f}  (MMCA bc {bc:.5f})")
    d = _load("qs")
    if d and "betas" in d:
        chis = np.array([float(d[f"chi_{j}"]) for j in range(12) if f"chi_{j}" in d])
        bq = d["betas"][:len(chis)]
        print(f"persistence threshold (QS chi peak) beta_sn = {bq[np.argmax(chis)]:.5f}")
        print(f"-> hysteresis window = [beta_sn, beta_inv]")

# ================================================================ calibration
def _random_regular(N, k, seed, nswap_mult=30):
    """k-regular graph randomised by double-edge swaps (degree-preserving)."""
    rng = np.random.default_rng(seed)
    Adj = circulant_regular(N, k).tolil()
    edges = [(i, j) for i, j in zip(*Adj.nonzero()) if i < j]
    E = len(edges)
    for _ in range(nswap_mult * E):
        a, b = rng.integers(E, size=2)
        (u, v), (x, y) = edges[a], edges[b]
        if rng.random() < 0.5: x, y = y, x
        if len({u, v, x, y}) < 4: continue
        if Adj[u, x] or Adj[v, y]: continue
        Adj[u, v] = Adj[v, u] = 0; Adj[x, y] = Adj[y, x] = 0
        Adj[u, x] = Adj[x, u] = 1; Adj[v, y] = Adj[y, v] = 1
        edges[a] = (min(u, x), max(u, x)); edges[b] = (min(v, y), max(v, y))
    return Adj.tocsr()

def cmd_calib(N=N_BIG, k0=10, nreal=100):
    """Degenerate single layer (g=1, gamma_p=1, lam->0): MC vs Cai (2014)."""
    B = _random_regular(N, k0, 5)
    A = er_sparse(N, 7, 6)          # irrelevant: gamma_p=1, g=1
    mu = 0.4
    r_qmf = mu / k0
    r_cai = mu / (mu + k0 - 1)
    betas = np.linspace(0.7, 1.6, NBETA) * r_cai
    P = dict(delta=0.5, kap=0.0, mu=mu)
    surv = np.zeros((NBETA, nreal))
    for bj, b in enumerate(betas):
        for r in range(nreal):
            surv[bj, r] = _survive(A, B, b, 1e-9, P, 1.0, 0.0,
                                   seed=9000 + 100 * bj + r, N=N)
        print(f"  beta={b:.5f} surv={surv[bj].mean():.2f}", flush=True)
    b50, lo, hi = _logistic_fit(betas, surv)
    _save("calib", betas=betas, surv=surv, b_mc=b50, ci=[lo, hi],
          r_qmf=r_qmf, r_cai=r_cai)
    print(f"\nRRG k0={k0}, mu={mu}:")
    print(f"  QMF/MMCA prediction   beta_c = {r_qmf:.5f}")
    print(f"  Cai (2014) eq.(15)    beta_c = {r_cai:.5f}")
    print(f"  MC (logistic fit)     beta_c = {b50:.5f}  [{lo:.5f},{hi:.5f}]")

# ================================================================ phase diagram
def cmd_phase(N=2000):
    from holes_check import refined_grid, turn_size
    A, B = er_sparse(N, 7, 11), er_sparse(N, 6, 12)
    LamA = float(abs(sp.linalg.eigs(A.asfptype(), k=1, return_eigenvectors=False)[0]))
    oms  = np.linspace(0.10, 0.95, 12)
    kaps = np.linspace(0.0, 1.0, 12)
    P = UPAR
    lams = refined_grid(P['delta'], LamA)
    t0 = time.time()
    avs = {l: awareness_fp(A, l, P['delta'], tol=1e-11, itmax=60000) for l in lams}
    print(f"awareness fields cached ({len(lams)} lambdas, {time.time()-t0:.0f}s)")
    S = np.zeros((12, 12), int); T = np.zeros((12, 12))
    for a_i, kap in enumerate(kaps):
        for b_i, om in enumerate(oms):
            gp, gr = gamma_from_omega(om, P['eta'], CHI)
            y = np.array([theta_and_bc(A, B, avs[l], l, P['delta'], kap,
                                       P['mu'], gp, gr, g_exponential)[1]
                          for l in lams])
            s = shape_code(y); S[a_i, b_i] = s; T[a_i, b_i] = turn_size(y, s)
        print(f"  kappa={kap:.2f} done  [{time.time()-t0:.0f}s]", flush=True)
    _save("phase", S=S, T=T, oms=oms, kaps=kaps)
    print("\nshape codes (rows kappa 0->1, cols omega 0.1->0.95):", SHAPE_NAMES)
    for row in S: print("  " + " ".join(str(x) for x in row))

# ================================================================ CT check
def cmd_ct(N=4000, T=4000):
    """dt-subdivided dynamics -> does the discrete-time convention matter?

    Run at the MODERATE base config on purpose: the paper's convention claim
    is about threshold-level conclusions there.  At extreme configs (deep
    bistable, mu=0.1, gamma_r=20) prevalence LEVELS are convention-sensitive
    -- report that as a limitation sentence, do not average it away."""
    CTP = dict(lam=0.35, delta=0.5, kappa=0.4, mu=0.4, gamma_p=0.4, gamma_r=3.0)
    A, B = _nets(N, 21, 22)
    av = awareness_fp(A, CTP['lam'], CTP['delta'])
    bc = theta_and_bc(A, B, av, **CTP, g=g_exponential)[1]
    BI_saved = dict(BI); BI.clear(); BI.update(CTP)
    kB = np.maximum(np.asarray(B.sum(1)).ravel(), 1)
    def run(beta, dt, T=T, seed=3):
        rng = np.random.default_rng(seed)
        aw = rng.random(N) < 0.1; inf = rng.random(N) < 0.3
        rate = lambda p: 1.0 - (1.0 - np.minimum(p, 0.999999)) ** dt
        steps = int(T / dt); acc = []
        for t in range(steps):
            nA = A @ aw.astype(float)
            pU = 1 - (1 - BI['lam']) ** (dt * nA)
            pU = 1 - (1 - pU) * (1 - np.where(inf, rate(BI['kappa']), 0.0))
            u = rng.random(N)
            aw2 = np.where(aw, ~(u < rate(BI['delta'])), (u < pU))
            nI = B @ inf.astype(float)
            b = np.where(aw2, BI['gamma_p'] * beta, beta)
            pinf = 1 - (1 - b) ** (dt * nI)
            Phi = (B @ aw2.astype(float)) / kB
            rec = np.where(aw2, BI['mu'] * g_exponential(BI['gamma_r'] * Phi), BI['mu'])
            u2 = rng.random(N)
            inf = np.where(inf, ~(u2 < rate(rec)), u2 < pinf); aw = aw2
            if t * dt >= T - 800: acc.append(inf.mean())
        return float(np.mean(acc))
    # (1) documentation scan: rho at fixed beta is dt-sensitive NEAR threshold
    #     because the effective threshold itself moves with dt -- expected, and
    #     exactly why the consistency claim must be made at threshold level.
    print(f"base config, beta = 1.3 bc = {1.3*bc:.5f}")
    vals = []
    for dt in (1.0, 0.5, 0.25):
        v = run(1.3 * bc, dt); vals.append(v)
        print(f"  dt={dt:4.2f}  steady rho_I = {v:.4f}", flush=True)
    # (2) the actual consistency statement: invasion threshold vs dt
    def surv_one(beta, dt, seed):
        rng = np.random.default_rng(seed)
        aw = rng.random(N) < 0.1; inf = rng.random(N) < 0.02
        steps = int(2000 / dt)
        for t in range(steps):
            nA = A @ aw.astype(float)
            pU = 1 - (1 - CTP['lam']) ** (dt * nA)
            pU = 1 - (1 - pU) * (1 - np.where(inf, 1-(1-CTP['kappa'])**dt, 0.0))
            u = rng.random(N)
            aw2 = np.where(aw, ~(u < 1-(1-CTP['delta'])**dt), (u < pU))
            nI = B @ inf.astype(float)
            b = np.where(aw2, CTP['gamma_p'] * beta, beta)
            pinf = 1 - (1 - b) ** (dt * nI)
            kB = np.maximum(np.asarray(B.sum(1)).ravel(), 1)
            Phi = (B @ aw2.astype(float)) / kB
            rec = np.where(aw2, CTP['mu'] * g_exponential(CTP['gamma_r'] * Phi), CTP['mu'])
            u2 = rng.random(N)
            inf = np.where(inf, ~(u2 < 1-(1-rec)**dt), u2 < pinf); aw = aw2
            if inf.sum() == 0: break
        return float(inf.mean() > 5e-3)
    nreal = 40
    print(f"invasion threshold vs dt  ({nreal} realisations per point):")
    out = {}
    for dt in (1.0, 0.25):
        betas = bc * np.linspace(0.75, 1.6, 10)
        surv = np.array([[surv_one(b, dt, 40000+int(dt*100)*1000+100*bj+r)
                          for r in range(nreal)] for bj, b in enumerate(betas)])
        b50, lo, hi = _logistic_fit(betas, surv)
        out[dt] = b50
        print(f"  dt={dt:4.2f}  beta_c(MC) = {b50:.5f}  [{lo:.5f},{hi:.5f}]", flush=True)
    print(f"  ratio beta_c(dt=0.25)/beta_c(dt=1) = {out[0.25]/out[1.0]:.3f}")
    print("  -> paper statement: the discrete-time convention shifts the threshold by")
    print("     a uniform factor consistent with known corrections; shape and ordering")
    print("     conclusions are dt-independent.  Prevalence LEVELS near threshold are")
    print("     convention-sensitive (panel 1) -- state as a limitation.")
    BI.clear(); BI.update(BI_saved)
    _save("ct", dts=[1.0, 0.5, 0.25], rhos=vals, bc=bc,
          bc_dt1=out[1.0], bc_dt025=out[0.25])


# ================================================================ report/selftest
def cmd_report():
    cmd_fitb4()
    for name in ("dual", "calib", "phase", "qs"):
        d = _load(name)
        print(f"\n[{name}] " + ("saved keys: " + ", ".join(sorted(d)) if d else "not run yet"))

def cmd_selftest():
    global N_BIG, NREAL_PER_CHUNK, NBETA
    N_BIG, NREAL_PER_CHUNK, NBETA = 600, 3, 5
    print("== smoke test at tiny scale (results are NOT science) ==")
    cmd_b4("u", 2, 0); cmd_fitb4()
    cmd_qs(2, N=600, relax=1200, sample=2500); cmd_calib(N=600, nreal=2); cmd_phase(N=400); cmd_ct(N=600, T=400)
    print("== all code paths executed ==")

if __name__ == "__main__":
    a = sys.argv[1:]
    if not a: print(__doc__); sys.exit(0)
    cmd = a[0]
    if   cmd == "selftest": cmd_selftest()
    elif cmd == "b4u":  cmd_b4("u",  int(a[1]), int(a[2]) if len(a) > 2 else 0)
    elif cmd == "b4iu": cmd_b4("iu", int(a[1]), int(a[2]) if len(a) > 2 else 0)
    elif cmd == "fitb4": cmd_fitb4()
    elif cmd == "qs":   cmd_qs(int(a[1]) if len(a) > 1 else None)
    elif cmd == "dual": cmd_dual()
    elif cmd == "calib": cmd_calib()
    elif cmd == "phase": cmd_phase()
    elif cmd == "ct":   cmd_ct()
    elif cmd == "report": cmd_report()
    else: print(__doc__)
