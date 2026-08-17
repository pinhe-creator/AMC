#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
holes_check.py
==============
The two robustness checks prompted by Cai et al., PRL 116, 258301 (2016).
Companion to panic_contagion.py (must be importable from the same directory).

  hole 2  localisation : is the Perron vector of diag(Theta) B^T localised on the
                         core in core-periphery networks, and is the Monte Carlo
                         infection actually confined there?
  hole 1  shape        : is the four-regime classification of beta_c(lambda) an
                         MMCA artefact?  Direct MC invasion-threshold measurement.

Usage
-----
    python holes_check.py ipr                 # hole 2, spectral + dynamical  (~4 min)
    python holes_check.py grid                # why the original lambda grid was wrong
    python holes_check.py turnscan            # find parameters with a large turn (~25 min)
    python holes_check.py thr <lambda>        # MC invasion threshold at one lambda (~45 s)
    python holes_check.py shape               # U regime: thr at six diagnostic lambdas
    python holes_check.py shape_iu            # inverted-U regime: same (~8 min)
    python holes_check.py bistable            # matched-initial-condition MMCA vs MC
    python holes_check.py cycle               # 2-cycle test (Gomez 2011 WOR pathology)
    python holes_check.py rescue              # sign reversal of the disclosure effect

Headline results (N=5000, ER/ER, <k_A>=7, <k_B>=6):
    hole 2  CONFIRMED. N_eff = 1/IPR falls 1910 -> 373 as p_ratio 1 -> 32,
            and the core (400 of 4000 nodes) carries 71% of MC infections.
    hole 1  CLOSED.  Both non-monotone regimes are reproduced in Monte Carlo with
            the extremum at the same lambda:
              U          MMCA min @0.039 (legs  74% / 203%)
                         MC   min @0.039 (legs  11% / 157%)   ratio 0.88 - 1.37
              inverted-U MMCA max @0.034 (legs 19.4% / 26.6%)
                         MC   max @0.034 (legs 21.9% / 23.5%) ratio 1.09 - 1.21
            The MMCA/MC correction is lambda-dependent, and badly so when the
            protection factor gamma_p is extreme (U case, gamma_p=0.05).
"""
from __future__ import annotations
import sys, time
import numpy as np
sys.path.insert(0, '.')
from panic_contagion import (er_sparse, core_periphery, awareness_fp, theta_and_bc,
                             lifetimes, mmca_iterate, mc_run, g_exponential, chi_of,
                             gamma_from_omega, shape_code, SHAPE_NAMES, perron)

# the U-regime parameter point used throughout hole 1
UPAR  = dict(om=0.95, kap=1.0, eta=16.0, mu=0.7, delta=0.2)   # U regime (down-up)
IUPAR = dict(om=0.75, kap=0.0, eta=3.0,  mu=0.7, delta=0.15)  # inverted-U regime (up-down)
CHI = chi_of(1.2)


# ---------------------------------------------------------------- hole 2
def perron_vec(Th, B, itmax=60000, tol=1e-14):
    N = B.shape[0]; BT = B.T.tocsr()
    v = np.ones(N) / np.sqrt(N); lm = 0.0
    for _ in range(itmax):
        w = Th * (BT @ v); n = np.linalg.norm(w)
        if n == 0: return 0.0, v
        w /= n
        if abs(n - lm) < tol * max(1, n): return n, w
        lm = n; v = w
    return lm, v


def IPR(v):
    """Inverse participation ratio.  1/IPR = effective number of nodes carrying v."""
    v = np.abs(v); s2 = (v ** 2).sum()
    return float((v ** 4).sum() / s2 ** 2)


def cmd_ipr(N=4000, eta=6.0):
    Q = dict(lam=0.30, delta=0.5, kappa=0.4, mu=0.4)
    A = er_sparse(N, 7, 5); a = awareness_fp(A, Q['lam'], Q['delta'])
    print(f"N={N}, core = 10% = {int(0.1*N)} nodes.  Delocalised would give N_eff ~ N.")
    print(f"{'p_ratio':>8}{'k_core':>8}{'k_per':>7}{'Lmax':>9}{'N_eff':>8}{'core wt':>9}{'beta_c':>10}"
          f" | {'MC rho^I':>9}{'core rho':>9}{'per rho':>9}{'core shr':>9}")
    for pr in [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]:
        B, core = core_periphery(N, 6.0, 0.1, pr, seed=int(pr * 7) + 1)
        kB = np.asarray(B.sum(1)).ravel(); kBs = np.maximum(kB, 1)
        om = np.full(N, 0.5); gp, gr = gamma_from_omega(om, eta, CHI)
        r = np.exp(A @ np.log(np.maximum(1e-300, 1 - Q['lam'] * a)))
        nu = Q['mu'] * g_exponential(gr * (B @ a) / kBs)
        LU, LA, _, _, _ = lifetimes(r * (1 - Q['kappa']), Q['delta'], Q['mu'], nu)
        Th = (1 - a) * LU + gp * a * LA
        lm, v = perron_vec(Th, B)
        w = v ** 2; cw = w[core].sum() / w.sum(); bc = 1 / lm
        acc = np.zeros(N)
        for s in range(6):
            _, (_, inf) = mc_run(A, B, 1.3 * bc, Q['lam'], Q['delta'], Q['kappa'], Q['mu'],
                                 gp, gr, g_exponential, T=2500, burn=2400, seed=50 + s,
                                 init_frac=0.2)
            acc += inf.astype(float)
        acc /= 6
        print(f"{pr:8.1f}{kB[core].mean():8.1f}{kB[~core].mean():7.1f}{lm:9.2f}"
              f"{1/IPR(v):8.0f}{cw:9.3f}{bc:10.6f} | {acc.mean():9.4f}{acc[core].mean():9.4f}"
              f"{acc[~core].mean():9.4f}{acc[core].sum()/max(acc.sum(),1e-12):9.3f}")


# ---------------------------------------------------------------- hole 1
def _net(N=5000):
    return er_sparse(N, 7, 101), er_sparse(N, 6, 102)


def bc_curve(A, B, lams, om, kap, eta, mu, delta):
    gp, gr = gamma_from_omega(om, eta, CHI)
    return np.array([theta_and_bc(A, B, awareness_fp(A, l, delta), l, delta, kap, mu,
                                  gp, gr, g_exponential)[1] for l in lams])


def refined_grid(delta, LamA, n=34):
    """lambda grid refined just above lambda_c^A = delta / Lmax(A).
    A uniform grid MISSES the structure: a(lambda) rises steeply at the onset
    and then saturates, so the whole classification lives in a narrow window."""
    lcA = delta / LamA
    return np.unique(np.concatenate([np.geomspace(1.02 * lcA, 0.3, 20),
                                     np.geomspace(0.32, 1.0, max(n - 20, 4))]))


def turn_size(y, s):
    """Size of the non-monotone feature itself (not the total span)."""
    if s == 3: return (y[-1] - y.min()) / y.min()      # up-turn of a U
    if s == 4: return (y.max() - y[-1]) / y.max()      # fall of an inverted U
    return 0.0


def cmd_grid(N=5000):
    A, B = _net(N)
    LamA = float(np.max(np.abs(np.linalg.eigvals(np.asarray(A.todense())))))
    print(f"Lmax(A) = {LamA:.3f}   lambda_c^A = delta/Lmax(A)")
    for tag, lams in [("uniform grid", np.linspace(0.02, 1.0, 25)),
                      ("refined grid", refined_grid(UPAR['delta'], LamA))]:
        y = bc_curve(A, B, lams, UPAR['om'], UPAR['kap'], UPAR['eta'],
                     UPAR['mu'], UPAR['delta'])
        s = shape_code(y)
        print(f"  {tag:14} n={len(lams):3d}  shape={SHAPE_NAMES[s]:<22} "
              f"turn={turn_size(y,s)*100:7.1f}%  span={(y.max()-y.min())/y.min()*100:6.1f}%")
    print("  -> the uniform grid under-resolves the onset region and mis-sizes the turn.")


def cmd_turnscan(N=2000):
    A, B = _net(N)
    LamA = float(np.max(np.abs(np.linalg.eigvals(np.asarray(A.todense())))))
    best = {3: (0,), 4: (0,)}; n = 0
    for om in [0.2, 0.35, 0.5, 0.65, 0.8, 0.95]:
        for kap in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]:
            for eta in [0.5, 1., 2., 4., 8., 16.]:
                for mu in [0.1, 0.3, 0.7]:
                    for delta in [0.2, 0.5, 0.9]:
                        n += 1
                        lams = refined_grid(delta, LamA)
                        y = bc_curve(A, B, lams, om, kap, eta, mu, delta)
                        s = shape_code(y)
                        if s not in (3, 4): continue
                        t = turn_size(y, s)
                        if t > best[s][0]: best[s] = (t, om, kap, eta, mu, delta)
    print(f"scanned {n} combinations")
    for s in (3, 4):
        if best[s][0] == 0: print(f"  {SHAPE_NAMES[s]}: none"); continue
        t, om, kap, eta, mu, delta = best[s]
        print(f"  strongest {SHAPE_NAMES[s]:<22} turn={t*100:6.1f}%  "
              f"om={om} kap={kap} eta={eta} mu={mu} delta={delta}")


def cmd_thr(lam, N=5000, nseed=10, betas=None, P=None):
    """MC invasion threshold at one lambda: survival fraction crossing 1/2."""
    A, B = _net(N); P = P or UPAR
    gp, gr = gamma_from_omega(P['om'], P['eta'], CHI)
    t0 = time.time()
    av = awareness_fp(A, lam, P['delta'], tol=1e-11, itmax=60000)
    bc = theta_and_bc(A, B, av, lam, P['delta'], P['kap'], P['mu'], gp, gr, g_exponential)[1]
    if betas is None: betas = np.linspace(0.8, 2.4, 8) * bc
    surv = []
    for b in betas:
        s = sum(mc_run(A, B, b, lam, P['delta'], P['kap'], P['mu'], gp, gr, g_exponential,
                       T=1600, burn=1100, seed=1700 + sd, init_frac=0.02)[0] > 1e-4
                for sd in range(nseed))
        surv.append(s / nseed)
    surv = np.array(surv); k = int(np.argmax(surv >= 0.5))
    if surv.max() < 0.5: bmc = np.nan
    elif k == 0: bmc = betas[0]
    else:
        x0, x1, y0, y1 = betas[k-1], betas[k], surv[k-1], surv[k]
        bmc = x0 + (0.5 - y0) * (x1 - x0) / (y1 - y0)
    print(f"lam={lam:6.3f}  a={av.mean():.4f}  bc_MMCA={bc:.5f}  bc_MC={bmc:.5f}  "
          f"ratio={bmc/bc:.3f}  ({time.time()-t0:.0f}s)")
    print("   surv:" + "".join(f"{v:5.1f}" for v in surv))
    return bc, bmc


def cmd_shape():
    print("MC invasion threshold at six lambdas (U regime).  ~45 s each.")
    res = [(l,) + cmd_thr(l) for l in (0.026, 0.033, 0.039, 0.055, 0.300, 1.000)]
    r = np.array(res)
    print(f"\n{'lambda':>8}{'bc MMCA':>10}{'bc MC':>9}{'MC/MMCA':>9}")
    for l, a, b in res: print(f"{l:8.3f}{a:10.5f}{b:9.5f}{b/a:9.3f}")
    for nm, col in (("MMCA", 1), ("MC", 2)):
        y = r[:, col]; i = int(np.nanargmin(y))
        print(f"{nm:5}: min at lam={r[i,0]:.3f}, left leg {(y[0]/y[i]-1)*100:5.0f}%, "
              f"right leg {(y[-1]/y[i]-1)*100:5.0f}%")


def cmd_ushape_iu():
    """Inverted-U regime: MC invasion threshold at six lambdas.  ~80 s each."""
    print("inverted-U regime om=0.75 kap=0.0 eta=3.0 mu=0.7 delta=0.15  (lambda_c^A=0.017)")
    bet = np.linspace(0.085, 0.155, 13)
    res = [(l,) + cmd_thr(l, betas=bet, P=IUPAR)
           for l in (0.017, 0.024, 0.034, 0.050, 0.090, 0.600)]
    print(f"\n{'lambda':>8}{'bc MMCA':>10}{'bc MC':>9}{'MC/MMCA':>9}")
    for l, a, b in res: print(f"{l:8.3f}{a:10.5f}{b:9.5f}{b/a:9.3f}")
    for nm, k in (("MMCA", 1), ("MC", 2)):
        v = np.array([r[k] for r in res]); j = int(np.argmax(v))
        print(f"{nm:5}: max at lam={res[j][0]:.3f}  rise={(v[j]/v[0]-1)*100:5.1f}%  "
              f"fall={(1-v[-1]/v[j])*100:5.1f}%")


def cmd_bistable(N=5000):
    """Matched initial conditions.  Near lambda_c^A both MMCA and MC are bistable."""
    A, B = _net(N); P = UPAR
    gp, gr = gamma_from_omega(P['om'], P['eta'], CHI)
    LamA = float(np.max(np.abs(np.linalg.eigvals(np.asarray(A.todense())))))
    lcA = P['delta'] / LamA; beta = 0.045
    lams = np.unique(np.concatenate([np.geomspace(1.02*lcA, 0.3, 8), np.geomspace(0.4, 1.0, 3)]))
    print(f"lambda_c^A={lcA:.4f}  beta={beta}")
    print(f"{'lambda':>8}{'bc MMCA':>10}|{'MMCA big':>10}{'MMCA sml':>10}|{'MC big':>9}{'MC sml':>9}{'sd sml':>8}")
    for l in lams:
        bc = theta_and_bc(A, B, awareness_fp(A, l, P['delta']), l, P['delta'], P['kap'],
                          P['mu'], gp, gr, g_exponential)[1]
        rb, _ = mmca_iterate(A, B, beta, l, P['delta'], P['kap'], P['mu'], gp, gr,
                             g_exponential, T=3000, seed=0.25)
        rs, _ = mmca_iterate(A, B, beta, l, P['delta'], P['kap'], P['mu'], gp, gr,
                             g_exponential, T=3000, seed=1e-4)
        vb = [mc_run(A, B, beta, l, P['delta'], P['kap'], P['mu'], gp, gr, g_exponential,
                     T=2200, burn=1200, seed=900+s, init_frac=0.25)[0] for s in range(5)]
        vs = [mc_run(A, B, beta, l, P['delta'], P['kap'], P['mu'], gp, gr, g_exponential,
                     T=2200, burn=1200, seed=950+s, init_frac=0.002)[0] for s in range(5)]
        print(f"{l:8.3f}{bc:10.5f}|{rb:10.4f}{rs:10.4f}|{np.mean(vb):9.4f}"
              f"{np.mean(vs):9.4f}{np.std(vs):8.4f}")
    print("  a large sd in the small-seed MC column = some realisations survive, some die")
    print("  = the T4 backward bifurcation, seen in MMCA and MC simultaneously.")


# ---------------------------------------------------------------- extras
def cmd_cycle(N=2000):
    """Gomez et al. (2011) report that the WITHOUT-REINFECTION variant of MMCA can
    converge to a 2-cycle rather than a fixed point at high mu and beta.  Our model
    is the WOR variant, so this must be checked.  Verdict: the pathology appears in
    the degenerate single-layer limit only at mu -> 1; the four-state model is a
    fixed point everywhere tested, including mu = 1."""
    A, B = _net(N)
    def four_state(beta, lam, delta, kappa, mu, gp, gr, g, T=4000, seed=0.2):
        kB = np.maximum(np.asarray(B.sum(1)).ravel(), 1)
        gpv = np.broadcast_to(np.asarray(gp, float), (N,))
        grv = np.broadcast_to(np.asarray(gr, float), (N,))
        a0 = awareness_fp(A, lam, delta)
        u = np.full(N, seed*(1-a0.mean())); w = np.full(N, seed*a0.mean())
        a = np.maximum(a0, seed); hist = []
        for t in range(T):
            r = np.exp(A @ np.log(np.maximum(1e-300, 1-lam*a))); rho = r*(1-kappa)
            eps = u + w; nu = mu*g(grv*(B@a)/kB)
            qU = np.exp(B @ np.log(np.maximum(1e-300, 1-beta*eps)))
            qA = np.exp(B @ np.log(np.maximum(1e-300, 1-gpv*beta*eps)))
            sU, sA = 1-a-u, a-w
            tsU, tsA = sU*r + sA*delta, sU*(1-r) + sA*(1-delta)
            teU, teA = u*rho + w*delta,  u*(1-rho) + w*(1-delta)
            u, w, a = tsU*(1-qU)+teU*(1-mu), tsA*(1-qA)+teA*(1-nu), tsA+teA
            hist.append((u+w).mean())
        h = np.array(hist[-200:])
        return h[-1], np.max(np.abs(np.diff(h))), np.max(np.abs(h[2:]-h[:-2]))
    def single_layer(beta, mu, wir=False, T=3000, seed=0.2):
        p = np.full(N, seed); hist = []
        for t in range(T):
            q = np.exp(B @ np.log(np.maximum(1e-300, 1-beta*p)))
            p = ((1-q) + (1-mu)*p*q) if wir else ((1-p)*(1-q) + (1-mu)*p)
            hist.append(p.mean())
        h = np.array(hist[-200:])
        return h[-1], np.max(np.abs(np.diff(h))), np.max(np.abs(h[2:]-h[:-2]))
    v = lambda x: "2-CYCLE" if (x[1] > 1e-10 and x[2] < 1e-6) else ("FIXED POINT" if x[1] < 1e-10 else "?")
    print("degenerate single-layer limit (g==1, gamma_p=1):")
    print(f"  {'mu':>5}{'beta':>7} | {'WOR':>26} | {'WIR':>26}")
    for mu in [0.5, 0.9, 1.0]:
        for beta in [0.3, 0.6, 0.9]:
            a_, b_ = single_layer(beta, mu, False), single_layer(beta, mu, True)
            print(f"  {mu:5.2f}{beta:7.2f} | rho={a_[0]:.4f} d1={a_[1]:.1e} {v(a_):>12} |"
                  f" rho={b_[0]:.4f} d1={b_[1]:.1e} {v(b_):>12}")
    print("\nfour-state model at the parameter points used in the paper:")
    cases = [("Jensen  mu=0.4", 0.35, 0.5, 0.4, 0.4, 0.4, 3.0),
             ("shape U mu=0.7", 0.186, 0.2, 1.0, 0.7, 0.05, 16*CHI*0.95),
             ("shape iU mu=0.7", 0.034, 0.15, 0.0, 0.7, 0.25, 3*CHI*0.75),
             ("hysteresis mu=0.1", 0.04, 0.5, 1.0, 0.1, 1.0, 20.0),
             ("stress   mu=1.0", 0.35, 0.5, 0.4, 1.0, 0.4, 3.0)]
    for tag, lam, delta, kap, mu, gp, gr in cases:
        bc = theta_and_bc(A, B, awareness_fp(A, lam, delta), lam, delta, kap, mu,
                          gp, gr, g_exponential)[1]
        for f in (1.5, 3.0):
            x = four_state(min(f*bc, 0.95), lam, delta, kap, mu, gp, gr, g_exponential)
            print(f"  {tag:20} beta={min(f*bc,0.95):7.4f} rho={x[0]:.4f} "
                  f"d1={x[1]:.1e} d2={x[2]:.1e}  {v(x)}")


def cmd_rescue(N=2000):
    """Sign reversal of the disclosure effect.  Replace the run response by
           nu_i = mu * [ g(gamma_r Phi_i) + gamma_s Phi_i ],
    i.e. disclosure also triggers supervisory intervention.  The mechanism predicts

        sign( d beta_c / d kappa ) = sign( nu_AI - mu ),

    so kappa is harmful, inert or beneficial according to whether the disclosed
    distressed bank recovers more slowly than, as fast as, or faster than an
    undisclosed one.  This generalises Theorem 2 (kappa enters iff g != 1)."""
    A, B = _net(N)
    lam, delta, mu, gp = 0.35, 0.5, 0.4, 0.4
    a = awareness_fp(A, lam, delta)
    kB = np.maximum(np.asarray(B.sum(1)).ravel(), 1)
    Phi = ((B @ a)/kB).mean()
    def bc(kappa, gr, gs):
        r = np.exp(A @ np.log(np.maximum(1e-300, 1-lam*a))); rho = r*(1-kappa)
        nu = np.minimum(1.0, mu*(g_exponential(gr*(B@a)/kB) + gs*(B@a)/kB))
        LU, LA, _, _, _ = lifetimes(rho, delta, mu, nu)
        Th = (1-a)*LU + gp*a*LA
        BT = B.T.tocsr(); lm, _ = perron(lambda v: Th*(BT@v), N)
        return 1.0/lm
    print(f"<a>={a.mean():.4f}  <Phi>={Phi:.4f}   nu_AI/mu = g(gamma_r*Phi) + gamma_s*Phi")
    print(f"{'gamma_r':>8}{'gamma_s':>9}{'nu_AI/mu':>10}{'bc(k=0)':>11}{'bc(k=1)':>11}"
          f"{'difference':>13}   verdict")
    for gr, gs in [(3., 0.), (3., .5), (3., 1.39), (3., 1.5), (3., 2.5),
                   (0., 0.), (0., .5), (0., 1.), (1., 1.), (6., 3.)]:
        ratio = float(g_exponential(gr*Phi) + gs*Phi)
        v0, v1 = bc(0.0, gr, gs), bc(1.0, gr, gs); d = v1 - v0
        ver = ("kappa HARMFUL" if d < -1e-12 else
               "kappa BENEFICIAL" if d > 1e-12 else "kappa INERT")
        print(f"{gr:8.1f}{gs:9.2f}{ratio:10.3f}{v0:11.6f}{v1:11.6f}{d:+13.2e}   {ver}")
    print("\n  the reversal sits exactly at nu_AI/mu = 1: the sign of the disclosure")
    print("  effect is the sign of what disclosure does to the exposed bank's recovery.")


CMDS = dict(ipr=cmd_ipr, grid=cmd_grid, turnscan=cmd_turnscan,
            shape=cmd_shape, shape_iu=cmd_ushape_iu, bistable=cmd_bistable,
            cycle=cmd_cycle, rescue=cmd_rescue)

if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else "ipr"
    if c == "thr":
        cmd_thr(float(sys.argv[2]))
    elif c in CMDS:
        CMDS[c]()
    else:
        print(__doc__); print("commands:", ", ".join(CMDS), ", thr <lambda>")
