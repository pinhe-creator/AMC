#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
panic_contagion.py
==================
Creditor runs and the double-edged role of information in financial contagion
on multiplex networks.  Single-file reference implementation.

Everything from the four derivation notes lives here:

  Part 1  response function g from the global game        (note: g 的微观基础)
  Part 2  networks
  Part 3  MMCA: awareness fixed point, two-type threshold (note: T1)
  Part 4  homogeneous scalar map + branch continuation    (note: T4)
  Part 5  centre-manifold coefficient B, closed form      (note: T4 补编)
  Part 6  agent-based Monte Carlo                         (note: 数值实验)
  Part 7  reproduction commands + self-test

Requires: numpy, scipy.  matplotlib only for `figures`.

Usage
-----
    python panic_contagion.py selftest        # verifies every claim below (~3 min)
    python panic_contagion.py threshold       # T1: formula vs 2N spectrum vs nonlinear MMCA
    python panic_contagion.py shapes          # T1 sec.7.2: (kappa,omega) shape phase diagram
    python panic_contagion.py bifurcation     # T4: kappa=0 => forward, hysteresis widths
    python panic_contagion.py coefficient     # T4 supp: B decomposition + closed form + scaling
    python panic_contagion.py montecarlo      # numerics A: MMCA vs MC, Jensen gap
    python panic_contagion.py hysteresis_mc   # numerics A3: bistability in MC
    python panic_contagion.py topology        # numerics B/C: core-periphery, interlayer corr
    python panic_contagion.py delta_window    # is there a delta window? (design question)
    python panic_contagion.py figures         # writes the three png figures

Model (discrete time, two stages per step: information, then solvency)
---------------------------------------------------------------------
states  US / UI / AS / AI     A = information layer, B = exposure layer
  info : U->A w.p. 1-r_i, r_i = prod_j (1 - A_ji lam p_j^A);  UI->AI extra w.p. kappa
         A->U w.p. delta.        rho_i := r_i (1-kappa)
  solv : S->I w.p. 1-q_i, q_i = prod_j (1 - B_ji beta_i p_j^I), beta_i = beta or gamma_p*beta
         I->S w.p. mu (if U) or nu_i = mu*g(gamma_r*Phi_i) (if A)
         Phi_i = (B a)_i / k_i^B  = aware share of i's creditors
"""

from __future__ import annotations
import sys, time
import numpy as np

try:
    import scipy.sparse as sp
    from scipy.optimize import fsolve, brentq
    from scipy.stats import spearmanr
    HAVE_SCIPY = True
except Exception:                                            # pragma: no cover
    HAVE_SCIPY = False


# =============================================================================
# Part 1.  Run response function g  (global-game microfoundation)
# =============================================================================
# Proposition 1:   theta*(phi) = chi * omega * phi,  chi = (1-z)/(R-z)
# Proposition 2:   g(phi) = Fbar(chi*omega*phi) / Fbar(0)
#                  => g is the survival function of the bank-fundamental
#                     distribution, and -d log g/d phi = chi*omega*h(.)  (hazard)
# Corollary 2.3:   gamma_p = 1 - omega,   gamma_r = chi*omega/s
# Corollary 2.2:   point-mass fundamentals  <=>  Heaviside g

def chi_of(R: float, z: float = 0.0) -> float:
    """Run aggressiveness chi = (1-z)/(R-z);  R = gross rollover return, z = recovery."""
    return (1.0 - z) / (R - z)


def g_exponential(x):
    """Exponential fundamentals, constant hazard.  Gives U-shaped beta_c(lambda)."""
    return np.exp(-np.asarray(x, dtype=float))


def g_weibull(k: float):
    """Weibull(k) fundamentals.  k>1 => h(0)=0 => inverted-U beta_c(lambda)."""
    return lambda x: np.exp(-np.power(np.maximum(np.asarray(x, float), 0.0), k))


def g_lomax(x):
    """Lomax/Pareto-II fundamentals (DFR).  g(x)=1/(1+x)."""
    return 1.0 / (1.0 + np.asarray(x, dtype=float))


def g_uniform(x):
    """Uniform fundamentals.  Degenerate: beta_c(lambda) is strictly monotone."""
    return np.maximum(0.0, 1.0 - np.asarray(x, dtype=float))


def g_sigmoid(s: float, x0: float):
    """One-parameter steepness family: s->inf is the Heaviside step at x0.
    Normalised so g(0)=1.  Used to measure the Jensen gap."""
    c = 1.0 / (1.0 + np.exp(-s * x0))
    def g(x):
        return (1.0 / (1.0 + np.exp(np.clip(s * (np.asarray(x, float) - x0), -500, 500)))) / c
    return g


def g_one(x):
    """No run channel (pure suppression baseline)."""
    return np.ones_like(np.asarray(x, dtype=float))


def gamma_from_omega(omega, eta: float, chi: float):
    """Corollary 2.3: (gamma_p, gamma_r) from the single behavioural intensity omega.
    eta = 1/s is the inverse scale of the fundamental distribution."""
    return 1.0 - np.asarray(omega, float), eta * chi * np.asarray(omega, float)


# =============================================================================
# Part 2.  Networks   (sparse; all undirected, simple)
# =============================================================================

def er_sparse(N: int, kbar: float, seed: int):
    g = np.random.default_rng(seed)
    M = int(round(N * kbar / 2))
    r = g.integers(0, N, size=int(M * 1.4)); c = g.integers(0, N, size=int(M * 1.4))
    m = r != c; r, c = r[m], c[m]
    key = np.minimum(r, c) * N + np.maximum(r, c)
    _, idx = np.unique(key, return_index=True)
    r, c = r[idx][:M], c[idx][:M]
    A = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(N, N)).tocsr()
    A = A + A.T; A.data[:] = 1.0
    return A.tocsr()


def ba_sparse(N: int, m: int, seed: int):
    g = np.random.default_rng(seed)
    tgt = list(range(m)); rep = []; rows = []; cols = []
    for v in range(m, N):
        for t in set(tgt):
            rows += [v, t]; cols += [t, v]; rep += [v, t]
        rep += tgt
        tgt = list(g.choice(rep, size=m, replace=False)) if len(rep) >= m else list(range(m))
    A = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(N, N)).tocsr()
    A.data[:] = 1.0; A.setdiag(0); A.eliminate_zeros()
    return A


def core_periphery(N: int, kbar: float, frac_core=0.10, p_ratio=1.0, seed=0):
    """Fixed expected edge count; p_ratio=1 is ER, larger is a denser core."""
    g = np.random.default_rng(seed); nc = int(N * frac_core)
    core = np.zeros(N, bool); core[:nc] = True
    E = int(round(N * kbar / 2))
    W = np.array([[p_ratio ** 2, p_ratio], [p_ratio, 1.0]])
    npair = np.array([[nc * (nc - 1) / 2, nc * (N - nc)], [0.0, (N - nc) * (N - nc - 1) / 2]])
    Z = W[0, 0] * npair[0, 0] + W[0, 1] * npair[0, 1] + W[1, 1] * npair[1, 1]
    s = E / max(Z, 1e-12)
    rows = []; cols = []
    def add(bi, bj, p):
        ii = np.where(core)[0] if bi == 0 else np.where(~core)[0]
        jj = np.where(core)[0] if bj == 0 else np.where(~core)[0]
        n = len(ii) * len(jj) if bi != bj else len(ii) * (len(ii) - 1) // 2
        k = g.binomial(max(n, 0), min(max(p, 0.0), 1.0))
        a = g.choice(ii, size=k); b = g.choice(jj, size=k)
        m = a != b; rows.extend(a[m]); cols.extend(b[m])
    add(0, 0, s * W[0, 0]); add(0, 1, s * W[0, 1]); add(1, 1, s * W[1, 1])
    A = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(N, N)).tocsr()
    A = A + A.T; A.data[:] = 1.0; A.setdiag(0); A.eliminate_zeros()
    return A.tocsr(), core


def circulant_regular(N: int, k: int):
    """k-regular ring lattice; makes the network code reduce exactly to the scalar map."""
    M = np.zeros((N, N))
    for d in range(1, k // 2 + 1):
        for i in range(N):
            M[i, (i + d) % N] = 1; M[(i + d) % N, i] = 1
    return sp.csr_matrix(M)


def relabel_for_correlation(A, kA, kB, mode: str, seed=0):
    """Permute layer-A node labels to set corr(k_A,k_B) to +1 / random / -1.
    Both degree sequences and both topologies are preserved exactly ([07]'s design)."""
    N = A.shape[0]; rng = np.random.default_rng(seed)
    oA, oB = np.argsort(kA), np.argsort(kB)
    p = np.empty(N, int)
    if mode == 'max':    p[oA] = oB
    elif mode == 'min':  p[oA] = oB[::-1]
    else:                p[oA] = rng.permutation(oB)
    P = sp.coo_matrix((np.ones(N), (np.arange(N), p)), shape=(N, N)).tocsr()
    return (P.T @ A @ P).tocsr()


# =============================================================================
# Part 3.  MMCA  (T1)
# =============================================================================

def awareness_fp(A, lam, delta, tol=1e-13, itmax=40000):
    """T1 Prop.1: the unique disease-free UAU fixed point.  lambda_c^A = delta/Lmax(A)."""
    N = A.shape[0]; a = np.full(N, 0.3)
    for _ in range(itmax):
        r = np.exp(A @ np.log(np.maximum(1e-300, 1 - lam * a)))
        new = (1 - r) / (delta + 1 - r)
        if np.max(np.abs(new - a)) < tol:
            a = new; break
        a = new
    return a if a.max() > 1e-12 else np.zeros(N)


def lifetimes(rho, delta, mu, nu):
    """T1 sec.5 closed forms.  Returns (L^U, L^A, phi^U, phi^A, D).
    L = expected infectious lifetime by entry type; phi = share of it spent in AI."""
    x, y = 1 - mu, 1 - nu
    D = (1 - rho * x) * (1 - (1 - delta) * y) - delta * x * (1 - rho) * y
    LU = (1 + (delta - rho) * y) / D
    LA = (1 + (delta - rho) * x) / D
    phiU = (1 - rho) * y / (1 + (delta - rho) * y)
    phiA = (1 - rho * x) / (1 + (delta - rho) * x)
    return LU, LA, phiU, phiA, D


def perron(matvec, N, itmax=40000, tol=1e-13):
    v = np.ones(N) / np.sqrt(N); lm = 0.0
    for _ in range(itmax):
        w = matvec(v); n = np.linalg.norm(w)
        if n == 0: return 0.0, v
        w /= n
        if abs(n - lm) < tol * max(1.0, n): return n, w
        lm = n; v = w
    return lm, v


def theta_and_bc(A, B, a, lam, delta, kappa, mu, gamma_p, gamma_r, g):
    """T1 Theorem 2:  beta_c = 1 / Lmax( diag(Theta) B^T ),
       Theta_i = (1-a_i) L_i^U + gamma_p a_i L_i^A."""
    N = A.shape[0]
    kB = np.maximum(np.asarray(B.sum(1)).ravel(), 1)
    gp = np.broadcast_to(np.asarray(gamma_p, float), (N,))
    gr = np.broadcast_to(np.asarray(gamma_r, float), (N,))
    r = np.exp(A @ np.log(np.maximum(1e-300, 1 - lam * a)))
    rho = r * (1 - kappa)
    Phi = (B @ a) / kB
    nu = mu * g(gr * Phi)
    LU, LA, _, _, _ = lifetimes(rho, delta, mu, nu)
    Th = (1 - a) * LU + gp * a * LA
    BT = B.T.tocsr()
    lm, _ = perron(lambda v: Th * (BT @ v), N)
    return Th, (1.0 / lm if lm > 0 else np.inf), dict(r=r, rho=rho, Phi=Phi, nu=nu, LU=LU, LA=LA)


def mmca_iterate(A, B, beta, lam, delta, kappa, mu, gamma_p, gamma_r, g,
                 T=8000, seed=1e-3, z0=None, tol=1e-13):
    """Full nonlinear four-state MMCA.  Returns (rho^I, state) with state=(u,w,a)."""
    N = A.shape[0]
    kB = np.maximum(np.asarray(B.sum(1)).ravel(), 1)
    gp = np.broadcast_to(np.asarray(gamma_p, float), (N,))
    gr = np.broadcast_to(np.asarray(gamma_r, float), (N,))
    a0 = awareness_fp(A, lam, delta)
    if z0 is None:
        u = np.full(N, seed * (1 - a0.mean())); w = np.full(N, seed * a0.mean())
        a = np.maximum(a0, seed)
    else:
        u, w, a = (x.copy() for x in z0)
    for _ in range(T):
        r = np.exp(A @ np.log(np.maximum(1e-300, 1 - lam * a))); rho = r * (1 - kappa)
        eps = u + w
        nu = mu * g(gr * (B @ a) / kB)
        qU = np.exp(B @ np.log(np.maximum(1e-300, 1 - beta * eps)))
        qA = np.exp(B @ np.log(np.maximum(1e-300, 1 - gp * beta * eps)))
        sU, sA = 1 - a - u, a - w
        tsU, tsA = sU * r + sA * delta, sU * (1 - r) + sA * (1 - delta)
        teU, teA = u * rho + w * delta,  u * (1 - rho) + w * (1 - delta)
        un, wn = tsU * (1 - qU) + teU * (1 - mu), tsA * (1 - qA) + teA * (1 - nu)
        an = tsA + teA                       # T4 Lemma: = autonomous UAU + kappa*r*u
        d = max(np.max(np.abs(un - u)), np.max(np.abs(wn - w)), np.max(np.abs(an - a)))
        u, w, a = un, wn, an
        if d < tol: break
    return float((u + w).mean()), (u, w, a)


def linear_operator_2N(A, B, beta, a, lam, delta, kappa, mu, gamma_p, gamma_r, g):
    """The full 2N x 2N linearised operator (dense; for verification only)."""
    N = A.shape[0]
    Bd = np.asarray(B.todense()) if sp.issparse(B) else np.asarray(B)
    kB = np.maximum(Bd.sum(1), 1)
    Ad = np.asarray(A.todense()) if sp.issparse(A) else np.asarray(A)
    r = np.exp(Ad @ np.log(np.maximum(1e-300, 1 - lam * a))); rho = r * (1 - kappa)
    nu = mu * g(gamma_r * (Bd @ a) / kB)
    BT = Bd.T
    J = np.zeros((2 * N, 2 * N))
    J[:N, :N] = (1 - a)[:, None] * beta * BT + np.diag(rho * (1 - mu))
    J[:N, N:] = (1 - a)[:, None] * beta * BT + np.eye(N) * (delta * (1 - mu))
    J[N:, :N] = gamma_p * a[:, None] * beta * BT + np.diag((1 - rho) * (1 - nu))
    J[N:, N:] = gamma_p * a[:, None] * beta * BT + np.diag((1 - delta) * (1 - nu))
    return J


# =============================================================================
# Part 4.  Homogeneous (k-regular) scalar map and branch continuation  (T4)
# =============================================================================

def hom_step(z, beta, P):
    """One step of the 3-variable map (u,w,a) = (p^UI, p^AI, p^A) on a k-regular graph."""
    u, w, a = z
    kA, kB = P['kA'], P['kB']
    lam, delta, kappa, mu = P['lam'], P['delta'], P['kappa'], P['mu']
    gp, gr, g = P['gamma_p'], P['gamma_r'], P['g']
    r = (1 - lam * a) ** kA; rho = r * (1 - kappa)
    eps = u + w
    qU = (1 - beta * eps) ** kB
    qA = (1 - gp * beta * eps) ** kB
    nu = mu * float(g(gr * a))
    sU, sA = 1 - a - u, a - w
    tsU, tsA = sU * r + sA * delta, sU * (1 - r) + sA * (1 - delta)
    teU, teA = u * rho + w * delta,  u * (1 - rho) + w * (1 - delta)
    return np.array([tsU * (1 - qU) + teU * (1 - mu),
                     tsA * (1 - qA) + teA * (1 - nu),
                     tsA + teA])


def hom_awareness(P):
    lam, delta, kA = P['lam'], P['delta'], P['kA']
    a = 0.5
    for _ in range(400000):
        r = (1 - lam * a) ** kA
        new = (1 - r) / (delta + 1 - r) if (delta + 1 - r) > 0 else 0.0
        if abs(new - a) < 1e-15: a = new; break
        a = new
    return a if a > 1e-12 else 0.0


def hom_beta_c(P):
    a = hom_awareness(P)
    if a <= 0:
        rho = 1 - P['kappa']; nu = P['mu'] * float(P['g'](0.0))
    else:
        rho = (1 - P['lam'] * a) ** P['kA'] * (1 - P['kappa']); nu = P['mu'] * float(P['g'](P['gamma_r'] * a))
    LU, LA, _, _, _ = lifetimes(rho, P['delta'], P['mu'], nu)
    Th = (1 - a) * LU + P['gamma_p'] * a * LA
    return 1.0 / (P['kB'] * Th), a


def bifurcation_direction(P, eps_list=(2e-4, 6e-4, 1.2e-3)):
    """d(beta)/d(eps) along the endemic branch as eps->0.  Negative => backward."""
    bc, a0 = hom_beta_c(P); pts = []
    for e in eps_list:
        got = None
        seeds = [1 - a0, 0.999, 0.5, 0.01] if a0 > 0 else [0.999, 0.5, 0.01, 0.1]
        for frac in seeds:
            def eq(v):
                F = hom_step(v[:3], v[3], P)
                return [F[0] - v[0], F[1] - v[1], F[2] - v[2], v[0] + v[1] - e]
            s, _, ier, _ = fsolve(eq, [e * frac, e * (1 - frac), max(a0, 1e-7), bc],
                                  full_output=True, xtol=1e-14)
            if ier == 1 and s[3] > 0 and np.isfinite(s[3]): got = s[3]; break
        if got is None: return bc, np.nan
        pts.append((e, got))
    e = np.array([p[0] for p in pts]); b = np.array([p[1] for p in pts])
    return bc, float(np.polyfit(e, b, 1)[0])


def hom_settle(z, beta, P, T=200000, tol=1e-14):
    for _ in range(T):
        zn = hom_step(z, beta, P)
        if np.max(np.abs(zn - z)) < tol: return zn
        z = zn
    return z


def hysteresis(P, bmax_mult=6.0, n=260, thr=1e-7):
    """Up-sweep (invasion) and down-sweep (persistence).  Returns the saddle-node."""
    bc, a0 = hom_beta_c(P)
    bs = np.linspace(0.02 * bc, bmax_mult * bc, n)
    up = []; z = np.array([1e-9, 1e-9, max(a0, 1e-9)])
    for b in bs:
        z = hom_settle(np.array([max(z[0], 1e-10), max(z[1], 1e-10), z[2]]), b, P)
        up.append(z[0] + z[1])
    dn = []
    for b in bs[::-1]:
        z = hom_settle(z, b, P); dn.append(z[0] + z[1])
    dn = np.array(dn[::-1]); up = np.array(up)
    alive = dn > thr
    b_sn = bs[np.argmax(alive)] if alive.any() else np.nan
    return dict(bs=bs, up=up, dn=dn, beta_c=bc, a0=a0, beta_sn=b_sn,
                width=(bc - b_sn) / bc if np.isfinite(b_sn) else 0.0)


def shape_code(y, tol=1e-10):
    """0 flat, 1 monotone up, 2 monotone down, 3 U (down-up), 4 inverted U, 5 more turns."""
    d0 = np.abs(np.diff(y)) > tol
    on = int(np.argmax(d0)) + 1 if d0.any() else 0
    yy = y[on:]
    if len(yy) < 5: return 0
    d = np.sign(np.diff(yy)); d = d[d != 0]
    if len(d) == 0: return 0
    ch = int(np.sum(d[1:] != d[:-1]))
    if ch == 0: return 1 if d[0] > 0 else 2
    if ch == 1: return 3 if d[0] < 0 else 4
    return 5

SHAPE_NAMES = {0: 'flat', 1: 'monotone up', 2: 'monotone down',
               3: 'U (down-up)', 4: 'inverted U (up-down)', 5: '2+ turns'}


# =============================================================================
# Part 5.  Centre-manifold coefficient B  (T4 supplement)
# =============================================================================

def _perron_pair(M):
    ev, V = np.linalg.eig(M); i = int(np.argmax(ev.real))
    v = np.abs(np.real(V[:, i]))
    evl, VL = np.linalg.eig(M.T); j = int(np.argmax(evl.real))
    w = np.abs(np.real(VL[:, j]))
    return float(ev[i].real), v, w


def B_coefficient(A, B, P):
    """Explicit second-order coefficient of the reduced map, term by term.
    P needs keys: lam, delta, kappa, mu, gamma_p, gamma_r, g, gprime.
    B > 0  <=>  backward (subcritical) bifurcation.
    slope_pred = d(beta)/d(eps_tot) at eps->0 (normalisation free)."""
    Ad = np.asarray(A.todense()) if sp.issparse(A) else np.asarray(A)
    Bd = np.asarray(B.todense()) if sp.issparse(B) else np.asarray(B)
    N = Bd.shape[0]
    lam, delta, kappa, mu = P['lam'], P['delta'], P['kappa'], P['mu']
    gp, gr, g, g1 = P['gamma_p'], P['gamma_r'], P['g'], P['gprime']
    kB = np.maximum(Bd.sum(1), 1)
    a = awareness_fp(sp.csr_matrix(Ad), lam, delta)
    r = np.exp(Ad @ np.log(np.maximum(1e-300, 1 - lam * a))); rho = r * (1 - kappa)
    Phi = (Bd @ a) / kB; nu = mu * g(gr * Phi)
    LU, LA, _, _, _ = lifetimes(rho, delta, mu, nu)
    Th = (1 - a) * LU + gp * a * LA
    lm, _, _ = _perron_pair(Th[:, None] * Bd.T); bc = 1.0 / lm
    J = linear_operator_2N(sp.csr_matrix(Ad), sp.csr_matrix(Bd), bc, a,
                           lam, delta, kappa, mu, gp, gr, g)
    ev, v, w = _perron_pair(J)
    vU, vA, wU, wA = v[:N], v[N:], w[:N], w[N:]
    dr = np.zeros((N, N))                                  # dr_i / da_j
    for j in range(N):
        dr[:, j] = -lam * Ad[j, :] * r / np.maximum(1e-300, 1 - lam * a[j])
    Ja = (1 - a)[:, None] * (-dr) + np.diag(r - delta)     # Jacobian of autonomous UAU
    alpha = np.linalg.solve(np.eye(N) - Ja, kappa * r * vU)  # slaved awareness response
    R = dr @ alpha                                          # <= 0
    G = mu * np.abs(g1(gr * Phi)) * gr * (Bd @ alpha) / kB  # >= 0
    vtot = vU + vA; Psi = Bd.T @ vtot
    e2 = 0.5 * (Psi ** 2 - (Bd.T @ (vtot ** 2)))
    Sig = (1 - a) * R + alpha * (delta - r)
    T_dep = np.sum(bc * Psi * (wU * (-vU * r - delta * vA)
                               + gp * wA * (-vU * (1 - r) - vA * (1 - delta))))
    T_cvx = np.sum(-bc ** 2 * e2 * (wU * (1 - a) + wA * a * gp ** 2))
    T_red = np.sum(bc * Psi * Sig * (wU - gp * wA))
    T_exp = np.sum((1 - kappa) * R * vU * (wU * (1 - mu) - wA * (1 - nu)))
    T_run = np.sum(wA * G * ((1 - rho) * vU + (1 - delta) * vA))
    wv = float(w @ v)
    Bc = (T_dep + T_cvx + T_red + T_exp + T_run) / wv
    Ac = float(np.sum(Psi * ((1 - a) * wU + gp * a * wA)) / wv)
    return dict(beta_c=bc, a0=a, B=Bc, A=Ac, slope_pred=-Bc / (Ac * float(np.sum(vtot)) / N),
                terms=dict(dep=T_dep / wv, cvx=T_cvx / wv, red=T_red / wv,
                           exp=T_exp / wv, run=T_run / wv))


def B_closed_form(P):
    """Exact closed form for lambda < lambda_c^A on a k-regular graph (T4 supp. sec.2).
    Returns (B, Btilde, slope).  Backward <=> Btilde > 0.  |g'(0)| passed as gp0."""
    lam, delta, kap, mu = P['lam'], P['delta'], P['kappa'], P['mu']
    gp, gr, kA, kB = P['gamma_p'], P['gamma_r'], P['kA'], P['kB']
    gp0 = P.get('gprime0', 1.0)
    m = 1 - (1 - delta) * (1 - mu)
    zeta = kap * (1 - mu) / m
    alpha = kap / (delta - lam * kA)
    Bt = (-(1 + zeta) * (1 + delta * zeta + gp * zeta * (1 - delta))
          - mu * (1 + zeta) ** 2 * (kB - 1) / (2 * kB)
          + (1 - gp) * (1 + zeta) * (kap - alpha)
          + gp0 * gr * alpha * (kap + (1 - delta) * zeta))
    return mu * Bt / (1 + zeta), Bt, -mu * Bt / (kB * (1 + zeta) ** 2)


def gamma_r_star(P):
    """Critical run intensity for backward bifurcation (lambda < lambda_c^A)."""
    f = lambda gr: B_closed_form({**P, 'gamma_r': gr})[1]
    return brentq(f, 1e-8, 1e9)


def gamma_r_star_asymptotic(P):
    """Small-kappa law:  gamma_r* ~ C (delta - lam*Lambda_A) / (|g'(0)| kappa^2)."""
    mu, delta, kB, kA = P['mu'], P['delta'], P['kB'], P['kA']
    return ((1 + mu * (kB - 1) / (2 * kB)) * (1 - (1 - delta) * (1 - mu))
            * (delta - P['lam'] * kA) / (P.get('gprime0', 1.0) * P['kappa'] ** 2))


# =============================================================================
# Part 6.  Agent-based Monte Carlo
# =============================================================================

def mc_run(A, B, beta, lam, delta, kappa, mu, gamma_p, gamma_r, g,
           T=3000, burn=1000, seed=0, init_frac=0.05, init_state=None):
    """Discrete-time individual-based simulation with the same two-stage convention."""
    N = A.shape[0]
    kB = np.maximum(np.asarray(B.sum(1)).ravel(), 1)
    rng = np.random.default_rng(seed)
    gp = np.broadcast_to(np.asarray(gamma_p, float), (N,))
    gr = np.broadcast_to(np.asarray(gamma_r, float), (N,))
    if init_state is None:
        inf = rng.random(N) < init_frac; aw = rng.random(N) < 0.1
    else:
        aw, inf = (x.copy() for x in init_state)
    acc = []; l1 = np.log(max(1e-300, 1 - lam))
    for t in range(T):
        nA = A @ aw.astype(float)
        p_stayU = np.exp(l1 * nA) * np.where(inf, 1 - kappa, 1.0)
        u = rng.random(N)
        aw2 = np.where(aw, u > delta, u > p_stayU)
        nI = B @ inf.astype(float)
        b = np.where(aw2, gp * beta, beta)
        p_esc = np.exp(np.log(np.maximum(1e-300, 1 - b)) * nI)
        Phi = (B @ aw2.astype(float)) / kB
        rec = np.where(aw2, mu * g(gr * Phi), mu)
        u2 = rng.random(N)
        inf = np.where(inf, u2 > rec, u2 > p_esc); aw = aw2
        if t >= burn: acc.append(inf.mean())
        if inf.sum() == 0 and t > burn + 50: break
    return (float(np.mean(acc)) if acc else 0.0), (aw, inf)


# =============================================================================
# Part 7.  Reproduction commands
# =============================================================================

def cmd_threshold():
    print("T1: beta_c formula vs full 2N spectrum vs nonlinear MMCA")
    N = 200; A = er_sparse(N, 6, 1); B = er_sparse(N, 5, 2)
    P = dict(lam=0.35, delta=0.6, kappa=0.4, mu=0.5, gamma_p=0.4, gamma_r=1.5, g=g_lomax)
    a = awareness_fp(A, P['lam'], P['delta'])
    _, bc, _ = theta_and_bc(A, B, a, **P)
    f = lambda b: np.max(np.abs(np.linalg.eigvals(
        linear_operator_2N(A, B, b, a, **P)))) - 1.0
    bc_num = brentq(f, 1e-8, 1.0, xtol=1e-14)
    print(f"  rho^A = {a.mean():.5f}")
    print(f"  beta_c (two-type formula) = {bc:.12f}")
    print(f"  beta_c (2N spectral)      = {bc_num:.12f}   rel.err {abs(bc-bc_num)/bc_num:.1e}")
    for fmul in [0.98, 1.02, 1.10]:
        r, _ = mmca_iterate(A, B, fmul * bc, **P, T=4000)
        print(f"  nonlinear MMCA at {fmul:.2f}*beta_c -> rho^I = {r:.3e}")
    print("\n  ablation ladder (T1 sec.6), analytic:")
    _, bc0, _ = theta_and_bc(A, B, a, **{**P, 'g': g_one})
    Ds = (1 - (1 - P['gamma_p']) * a)
    lm, _ = perron(lambda v: Ds * (B.T @ v), N)
    print(f"    g==1  -> {bc0:.10f}  vs  mu/Lmax(D_s B) = {P['mu']/lm:.10f}   [ = ref 07 ]")
    _, bcS, _ = theta_and_bc(A, B, a, **{**P, 'g': g_one, 'gamma_p': 1.0})
    lm2, _ = perron(lambda v: B.T @ v, N)
    print(f"    +no protection -> {bcS:.10f}  vs  mu/Lmax(B) = {P['mu']/lm2:.10f}   [ single layer ]")
    print("\n  kappa is a dead parameter iff g==1:")
    for nm, gg in [('g==1     ', g_one), ('g=1/(1+x)', g_lomax)]:
        vals = [theta_and_bc(A, B, a, **{**P, 'g': gg, 'kappa': k})[1] for k in (0, .5, 1)]
        print(f"    {nm}  beta_c(kappa=0,.5,1) = " + ", ".join(f"{v:.8f}" for v in vals))


def cmd_shapes(n=14):
    print("T1 sec.7.2: shape of beta_c(lambda) in the (kappa, omega) plane")
    N = 150; A = er_sparse(N, 7, 21); B = er_sparse(N, 6, 22)
    chi = chi_of(1.2); mu, delta, eta = 0.6, 0.8, 3.0
    lams = np.linspace(0.03, 1.0, 40); cache = {}
    def curve(om, kap):
        gp, gr = gamma_from_omega(om, eta, chi); out = []
        for l in lams:
            if l not in cache: cache[l] = awareness_fp(A, l, delta)
            out.append(theta_and_bc(A, B, cache[l], l, delta, kap, mu, gp, gr, g_exponential)[1])
        return np.array(out)
    oms = np.linspace(0.1, 0.95, n); kaps = np.linspace(0.0, 1.0, n)
    print("  rows = kappa (0 -> 1), cols = omega (0.1 -> 0.95);", SHAPE_NAMES)
    for k in kaps:
        print(f"  kappa={k:4.2f}  " + "".join(str(shape_code(curve(o, k))) for o in oms))


def cmd_bifurcation():
    print("T4: kappa = 0 forces a forward bifurcation; hysteresis grows with kappa")
    base = dict(kA=7, kB=6, lam=0.05, delta=0.5, kappa=1.0, mu=0.1,
                gamma_p=1.0, gamma_r=20.0, g=g_exponential)
    rng = np.random.default_rng(1); bad = n = 0
    for _ in range(120):
        P = dict(base, kappa=0.0, lam=rng.uniform(.1, 1), delta=rng.uniform(.05, .95),
                 mu=rng.uniform(.05, .95), gamma_p=rng.uniform(0, 1), gamma_r=rng.uniform(0, 8))
        _, sl = bifurcation_direction(P)
        if not np.isfinite(sl): continue
        n += 1; bad += (sl < 0)
    print(f"  kappa=0: backward cases {bad} / {n} usable random draws")
    print(f"\n  {'kappa':>6}{'beta_c':>11}{'slope':>12}{'beta_sn':>11}{'hyst width':>12}")
    for kap in [0.0, 0.05, 0.10, 0.20, 0.50, 1.0]:
        P = dict(base, kappa=kap)
        bc, sl = bifurcation_direction(P); H = hysteresis(P, n=180)
        w = H['width'] * 100
        print(f"  {kap:6.2f}{bc:11.6f}{sl:+12.5f}{H['beta_sn']:11.6f}"
              f"{(w if w > 0 else 0):11.2f}%")
    print(f"\n  lambda scan (kappa=1); lambda_c^A = delta/kA = {0.5/7:.5f}")
    for lam in [0.01, 0.05, 0.075, 0.09, 0.10, 0.15, 0.30]:
        bc, sl = bifurcation_direction(dict(base, lam=lam))
        print(f"    lam={lam:6.4f}  beta_c={bc:.6f}  slope={sl:+10.5f}  "
              f"{'BACKWARD' if sl < 0 else 'forward'}")


def cmd_coefficient():
    print("T4 supplement: explicit B coefficient, closed form, scaling laws")
    N = 60; kA = kB = 6
    A = circulant_regular(N, kA); B = circulant_regular(N, kB)
    Pn = dict(lam=0.05, delta=0.5, kappa=0.6, mu=0.1, gamma_p=0.5, gamma_r=20.0,
              g=g_exponential, gprime=lambda x: -np.exp(-x))
    Ph = dict(kA=kA, kB=kB, **{k: Pn[k] for k in
              ['lam', 'delta', 'kappa', 'mu', 'gamma_p', 'gamma_r']}, g=g_exponential)
    r = B_coefficient(A, B, Pn)
    print("  term decomposition:", {k: round(v, 8) for k, v in r['terms'].items()})
    print(f"  analytic slope d(beta)/d(eps) = {r['slope_pred']:.8f}")
    for e in (3e-4, 1e-4):
        def beta_at(x):
            for frac in (0.9, 0.99, 0.5, 0.1):
                def eq(v):
                    F = hom_step(v[:3], v[3], Ph)
                    return [F[0]-v[0], F[1]-v[1], F[2]-v[2], v[0]+v[1]-x]
                s, _, ier, _ = fsolve(eq, [x*frac, x*(1-frac), 1e-8, r['beta_c']],
                                      full_output=True, xtol=1e-15)
                if ier == 1 and s[3] > 0: return s[3]
            return np.nan
        sl = (beta_at(e) - beta_at(e/2)) / (e/2)
        print(f"    numeric slope at eps={e:.0e}: {sl:+.8f}  rel.err {abs(sl-r['slope_pred'])/abs(r['slope_pred']):.2e}")
    Pc = dict(Ph, gprime0=1.0)
    print(f"  closed form slope             = {B_closed_form(Pc)[2]:.8f}   (should match exactly)")
    print("\n  scaling: gamma_r* ~ kappa^-2   (lam=0.01, delta=0.5, mu=0.1, gamma_p=0.5)")
    for kap in [0.4, 0.1, 0.02, 0.005]:
        Q = dict(kA=kA, kB=kB, lam=0.01, delta=0.5, kappa=kap, mu=0.1,
                 gamma_p=0.5, gamma_r=1.0, gprime0=1.0)
        e, asy = gamma_r_star(Q), gamma_r_star_asymptotic(Q)
        print(f"    kappa={kap:6.3f}  exact={e:12.3f}  asymptotic={asy:12.3f}  ratio={e/asy:6.4f}")


def cmd_montecarlo():
    print("Numerics A: MMCA vs Monte Carlo, and the Jensen gap as g steepens")
    N = 2000; A = er_sparse(N, 7, 11); B = er_sparse(N, 6, 12)
    P = dict(lam=0.35, delta=0.5, kappa=0.4, mu=0.4, gamma_p=0.4)
    a = awareness_fp(A, P['lam'], P['delta'])
    kB = np.maximum(np.asarray(B.sum(1)).ravel(), 1)
    GR = 3.0; x0 = GR * ((B @ a) / kB).mean()
    print(f"  <a>={a.mean():.4f}  sigmoid centred at x0={x0:.4f} (worst case for Jensen)")
    def gap(gr, g, tag, nseed=4):
        _, bc, _ = theta_and_bc(A, B, a, P['lam'], P['delta'], P['kappa'], P['mu'],
                                P['gamma_p'], gr, g)
        bs = bc * np.linspace(0.85, 3.0, 12); rm = []; z = None
        for b in bs:
            r, z = mmca_iterate(A, B, b, P['lam'], P['delta'], P['kappa'], P['mu'],
                                P['gamma_p'], gr, g, T=4000, z0=z); rm.append(r)
        rc = [np.mean([mc_run(A, B, b, P['lam'], P['delta'], P['kappa'], P['mu'],
                              P['gamma_p'], gr, g, T=2500, burn=900, seed=200+s,
                              init_frac=0.15)[0] for s in range(nseed)]) for b in bs]
        rm, rc = np.array(rm), np.array(rc)
        def cr(x, y, lev=0.05):
            i = int(np.argmax(y >= lev))
            return np.nan if (i == 0 or y[-1] < lev) else \
                x[i-1] + (lev-y[i-1])*(x[i]-x[i-1])/(y[i]-y[i-1])
        b1, b2 = cr(bs, rm), cr(bs, rc); gp_ = (b2 - b1) / b1
        print(f"  {tag:30} beta_c={bc:.6f}  gap {gp_*100:+6.2f}%   max|drho| {np.max(np.abs(rm-rc)):.4f}")
        return gp_
    base = gap(0.0, g_one, "baseline: no runs")
    for s in [4, 30, 400]:
        g_ = gap(GR, g_sigmoid(s, x0), f"sigmoid s={s}")
        print(f"      -> excess over baseline: {100*(g_-base):+6.2f} pp")


def cmd_hysteresis_mc():
    print("Numerics A3: is the bistability an MMCA artefact?  (agent-based check)")
    N = 4000; A = er_sparse(N, 7, 21); B = er_sparse(N, 6, 22)
    kw = dict(lam=0.04, delta=0.5, kappa=1.0, mu=0.1, gamma_p=1.0, gamma_r=20.0)
    a = awareness_fp(A, kw['lam'], kw['delta'])
    _, bc, _ = theta_and_bc(A, B, a, **kw, g=g_exponential)
    print(f"  a0 = {a.mean():.5f} (below lambda_c^A)   beta_c(MMCA) = {bc:.6f}")
    bs = bc * np.linspace(0.25, 1.6, 14)
    up = [mmca_iterate(A, B, b, **kw, g=g_exponential, T=20000, seed=1e-4)[0] for b in bs]
    _, z = mmca_iterate(A, B, bs[-1], **kw, g=g_exponential, T=20000, seed=0.5)
    dn = []
    for b in bs[::-1]:
        r, z = mmca_iterate(A, B, b, **kw, g=g_exponential, T=20000, z0=z); dn.append(r)
    dn = np.array(dn[::-1])
    mup = [mc_run(A, B, b, **kw, g=g_exponential, T=3000, burn=1500, seed=7,
                  init_frac=0.002)[0] for b in bs]
    st = (np.zeros(N, bool), np.ones(N, bool)); mdn = []
    for b in bs[::-1]:
        v, st = mc_run(A, B, b, **kw, g=g_exponential, T=3000, burn=1500, seed=8,
                       init_state=st); mdn.append(v)
    mdn = np.array(mdn[::-1]); mup = np.array(mup)
    print(f"  {'beta/beta_c':>12}{'MMCA up':>10}{'MMCA dn':>10}{'MC up':>9}{'MC dn':>9}")
    for x, a1, a2, b1, b2 in zip(bs/bc, up, dn, mup, mdn):
        print(f"  {x:12.3f}{a1:10.4f}{a2:10.4f}{b1:9.4f}{b2:9.4f}")
    f = lambda x, y, t: x[np.argmax(y > t)] / bc if (y > t).any() else np.nan
    print(f"\n  MMCA window [{f(bs,dn,1e-4):.2f}, {f(bs,np.array(up),1e-4):.2f}]  "
          f"MC window [{f(bs,mdn,1e-3):.2f}, {f(bs,mup,1e-3):.2f}]")


def cmd_topology():
    print("Numerics B/C: core-periphery and interlayer degree correlation")
    N = 2000; chi = chi_of(1.2); eta = 6.0
    Q = dict(lam=0.30, delta=0.5, kappa=0.4, mu=0.4)
    A = er_sparse(N, 7, 5); a = awareness_fp(A, Q['lam'], Q['delta'])
    print(f"  B: fixed edge count, omega placement (equal means)")
    print(f"  {'p_ratio':>8}{'bc uniform':>12}{'(core-hi - core-lo)/bc':>24}")
    for pr in [1.0, 4.0, 16.0]:
        Bm, core = core_periphery(N, 6.0, 0.1, pr, seed=int(pr*7)+1)
        out = []
        for om in [np.full(N, 0.5), np.where(core, 0.8, 0.4667), np.where(core, 0.2, 0.5333)]:
            gp, gr = gamma_from_omega(om, eta, chi)
            out.append(theta_and_bc(A, Bm, a, Q['lam'], Q['delta'], Q['kappa'],
                                    Q['mu'], gp, gr, g_exponential)[1])
        print(f"  {pr:8.1f}{out[0]:12.6f}{(out[1]-out[2])/out[0]*100:23.1f}%")
    print("\n  C: interlayer degree correlation (BA/BA, degree sequences fixed)")
    Ab = ba_sparse(N, 3, 3); Bb = ba_sparse(N, 3, 4)
    kA = np.asarray(Ab.sum(1)).ravel(); kBv = np.asarray(Bb.sum(1)).ravel()
    Amx = relabel_for_correlation(Ab, kA, kBv, 'max')
    Amn = relabel_for_correlation(Ab, kA, kBv, 'min')
    print(f"    corr(+) = {spearmanr(np.asarray(Amx.sum(1)).ravel(), kBv).statistic:+.3f}   "
          f"corr(-) = {spearmanr(np.asarray(Amn.sum(1)).ravel(), kBv).statistic:+.3f}")
    print(f"    {'gamma_r':>9}{'bc corr(+)':>13}{'bc corr(-)':>13}{'change':>10}")
    for gr in [0, 1, 1.5, 2, 3, 5, 8]:
        v = []
        for AX in (Amx, Amn):
            aa = awareness_fp(AX, Q['lam'], Q['delta'])
            v.append(theta_and_bc(AX, Bb, aa, Q['lam'], Q['delta'], Q['kappa'],
                                  Q['mu'], 0.5, gr, g_exponential)[1])
        print(f"    {gr:9.1f}{v[0]:13.6f}{v[1]:13.6f}{(v[0]-v[1])/v[1]*100:9.2f}%")


def cmd_delta_window():
    """Design question: the run channel's damage is capped at ~1/delta, but small delta
    also pushes the information layer far above its own threshold.  Is there a window?"""
    print("Design check: does everything interesting need a narrow delta window?")
    N = 150; A = er_sparse(N, 7, 21); B = er_sparse(N, 6, 22)
    chi = chi_of(1.2); mu, eta, om = 0.6, 3.0, 0.6
    gp, gr = gamma_from_omega(om, eta, chi)
    lams = np.linspace(0.03, 1.0, 40)
    print(f"  {'delta':>7}{'lam_c^A':>9}{'max L^A/(1/mu)':>16}{'shape(kappa=0.2)':>20}{'shape(kappa=1)':>18}")
    for delta in [0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.95]:
        cap = 1/delta + 1 - mu
        row = []
        for kap in (0.2, 1.0):
            ys = []
            for l in lams:
                aa = awareness_fp(A, l, delta)
                ys.append(theta_and_bc(A, B, aa, l, delta, kap, mu, gp, gr, g_exponential)[1])
            row.append(SHAPE_NAMES[shape_code(np.array(ys))])
        lc = delta / np.max(np.abs(np.linalg.eigvals(np.asarray(A.todense()))))
        print(f"  {delta:7.2f}{lc:9.4f}{cap:16.2f}{row[0]:>20}{row[1]:>18}")
    print("\n  backward bifurcation vs delta (homogeneous, kappa=1, gamma_r=20, mu=0.1):")
    for delta in [0.05, 0.1, 0.2, 0.4, 0.6, 0.8]:
        P = dict(kA=7, kB=6, lam=0.5*delta/7, delta=delta, kappa=1.0, mu=0.1,
                 gamma_p=1.0, gamma_r=20.0, g=g_exponential)
        bc, sl = bifurcation_direction(P)
        H = hysteresis(P, n=140)
        print(f"    delta={delta:5.2f}  slope={sl:+10.4f}  {'BACKWARD' if sl<0 else 'forward '}"
              f"  hysteresis width={max(H['width'],0)*100:6.2f}%")


def cmd_figures():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    N = 150; A = er_sparse(N, 7, 21); B = er_sparse(N, 6, 22)
    chi = chi_of(1.2); mu, delta, eta = 0.6, 0.8, 3.0
    lams = np.linspace(0.03, 1.0, 45); cache = {}
    def curve(om, kap):
        gp, gr = gamma_from_omega(om, eta, chi); out = []
        for l in lams:
            if l not in cache: cache[l] = awareness_fp(A, l, delta)
            out.append(theta_and_bc(A, B, cache[l], l, delta, kap, mu, gp, gr, g_exponential)[1])
        return np.array(out)
    fig, ax = plt.subplots(figsize=(6, 4))
    for om, kap, st in [(0.30, 0.0, '-'), (0.60, 0.0, '--'), (0.60, 1.0, '-.'), (0.90, 1.0, ':')]:
        ax.plot(lams, curve(om, kap), st, lw=2, label=fr"$\omega$={om}, $\kappa$={kap}")
    ax.set_xlabel(r"$\lambda$"); ax.set_ylabel(r"$\beta_c$"); ax.legend(fontsize=8)
    ax.grid(alpha=.3); ax.set_title(r"$\beta_c(\lambda)$, exponential fundamentals")
    fig.tight_layout(); fig.savefig("betac_shapes.png", dpi=160)
    print("wrote betac_shapes.png")


def cmd_selftest():
    t0 = time.time(); ok = []
    print("=" * 70); print("SELF-TEST"); print("=" * 70)
    N = 120; A = er_sparse(N, 6, 1); B = er_sparse(N, 5, 2)
    P = dict(lam=0.35, delta=0.6, kappa=0.4, mu=0.5, gamma_p=0.4, gamma_r=1.5, g=g_lomax)
    a = awareness_fp(A, P['lam'], P['delta'])
    _, bc, _ = theta_and_bc(A, B, a, **P)
    bc_num = brentq(lambda b: np.max(np.abs(np.linalg.eigvals(
        linear_operator_2N(A, B, b, a, **P)))) - 1.0, 1e-8, 1.0, xtol=1e-14)
    e = abs(bc - bc_num) / bc_num; ok.append(("T1 threshold vs 2N spectrum", e < 1e-10, e))
    rho, delta, mu, nu = 0.4, 0.5, 0.6, 0.2
    LU, LA, phiU, phiA, D = lifetimes(rho, delta, mu, nu)
    M = np.array([[rho*(1-mu), delta*(1-mu)], [(1-rho)*(1-nu), (1-delta)*(1-nu)]])
    tot = np.zeros((2, 2)); Pm = np.eye(2)
    for _ in range(200000):
        tot += Pm; Pm = M @ Pm
        if Pm.max() < 1e-18: break
    e = max(abs(LU - tot.sum(0)[0]), abs(LA - tot.sum(0)[1]))
    ok.append(("T1 lifetimes vs absorbing chain", e < 1e-9, e))
    e = max(abs(phiU - tot[1, 0]/tot.sum(0)[0]), abs(phiA - tot[1, 1]/tot.sum(0)[1]))
    ok.append(("T1 phi (AI time share)", e < 1e-9, e))
    v = [theta_and_bc(A, B, a, **{**P, 'g': g_one, 'kappa': k})[1] for k in (0, .5, 1)]
    e = max(v) - min(v); ok.append(("T1 kappa dead iff g==1", e < 1e-12, e))
    P0 = dict(kA=7, kB=6, lam=0.3, delta=0.5, kappa=0.0, mu=0.4,
              gamma_p=0.6, gamma_r=5.0, g=g_exponential)
    _, sl = bifurcation_direction(P0)
    ok.append(("T4 kappa=0 => forward", (not np.isfinite(sl)) or sl > 0, sl))
    Nc = 60; Ac = circulant_regular(Nc, 6); Bc = circulant_regular(Nc, 6)
    Pn = dict(lam=0.05, delta=0.5, kappa=0.6, mu=0.1, gamma_p=0.5, gamma_r=20.0,
              g=g_exponential, gprime=lambda x: -np.exp(-x))
    r = B_coefficient(Ac, Bc, Pn)
    Pc = dict(kA=6, kB=6, gprime0=1.0, **{k: Pn[k] for k in
              ['lam', 'delta', 'kappa', 'mu', 'gamma_p', 'gamma_r']})
    e = abs(r['slope_pred'] - B_closed_form(Pc)[2]) / abs(r['slope_pred'])
    ok.append(("T4 supp closed form vs general B", e < 1e-10, e))
    Q = dict(kA=6, kB=6, lam=0.01, delta=0.5, kappa=0.005, mu=0.1,
             gamma_p=0.5, gamma_r=1.0, gprime0=1.0)
    ratio = gamma_r_star(Q) / gamma_r_star_asymptotic(Q)
    ok.append(("T4 supp gamma_r* ~ kappa^-2", abs(ratio - 1) < 0.05, ratio))
    Am = er_sparse(600, 7, 3); Bm = er_sparse(600, 6, 4)
    kw = dict(lam=0.35, delta=0.5, kappa=0.4, mu=0.4, gamma_p=0.4, gamma_r=3.0)
    am = awareness_fp(Am, kw['lam'], kw['delta'])
    _, bcm, _ = theta_and_bc(Am, Bm, am, **kw, g=g_exponential)
    lo, _ = mmca_iterate(Am, Bm, 0.9*bcm, **kw, g=g_exponential, T=6000)
    hi, _ = mmca_iterate(Am, Bm, 1.5*bcm, **kw, g=g_exponential, T=6000)
    ok.append(("MMCA dies below / lives above beta_c", lo < 1e-8 < hi, (lo, hi)))
    v_mc, _ = mc_run(Am, Bm, 2*bcm, **kw, g=g_exponential, T=1200, burn=400, seed=3)
    ok.append(("Monte Carlo runs and is endemic at 2*beta_c", v_mc > 0.05, v_mc))
    print()
    for name, good, val in ok:
        print(f"  [{'PASS' if good else 'FAIL'}]  {name:44} {val}")
    print(f"\n  {sum(g for _, g, _ in ok)}/{len(ok)} passed   ({time.time()-t0:.0f}s)")


COMMANDS = dict(selftest=cmd_selftest, threshold=cmd_threshold, shapes=cmd_shapes,
                bifurcation=cmd_bifurcation, coefficient=cmd_coefficient,
                montecarlo=cmd_montecarlo, hysteresis_mc=cmd_hysteresis_mc,
                topology=cmd_topology, delta_window=cmd_delta_window, figures=cmd_figures)

if __name__ == "__main__":
    if not HAVE_SCIPY:
        print("scipy is required."); sys.exit(1)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    if cmd not in COMMANDS:
        print(__doc__); print("commands:", ", ".join(COMMANDS)); sys.exit(1)
    COMMANDS[cmd]()
