#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_figures.py -- paper figures from phase1_results/*.npz
Requires panic_contagion.py, holes_check.py, phase1_mc.py in the same dir.

  python3 make_figures.py          -> figs/fig1_main.pdf|png, fig2_bistability, fig3_qs_hist, fig4_calib_ct

Fig 1  (main figure)  left: beta_c(lambda) MMCA curves (U and inverted-U regimes)
                             with MC thresholds (fine grid, 100 realisations, bootstrap CI)
                      right: (kappa, omega) shape diagram of beta_c(lambda)
Fig 2  bistability:   (a) QS prevalence + susceptibility across the transition
                      (b) single-seed invasion probability: bistable / kappa=0 twin / control
                      (c) 200-seed ignition in the metastable band + the four critical points
Fig 3  QS histograms across the persistence edge (log scale)
Fig 4  single-layer calibration vs Cai (2014) and dt-consistency of the invasion threshold
"""
import os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy.optimize import curve_fit

from panic_contagion import (er_sparse, awareness_fp, theta_and_bc, g_exponential,
                             gamma_from_omega, chi_of, SHAPE_NAMES)
from phase1_mc import _logistic_fit, UPAR, IUPAR, CHI
import scipy.sparse as sp

from panic_contagion import gamma_from_omega as _gfo
_GP2, _GR2 = (float(v) for v in _gfo(0.7, 40.0, CHI))   # v2 microfounded bistable config
RES, OUT = "phase1_results", "AMC_Figs"
RES2 = "phase2_results" if os.path.isdir("phase2_results") else RES   # v2 bistable data
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9.5, "axes.labelsize": 10, "legend.fontsize": 8.5,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
BIST = {"qs", "qs_fine", "onset_bi", "onset_ctrl", "nuc_k0", "nuc_big", "dual2"}
def L(n):
    root = RES2 if n in BIST else RES
    return dict(np.load(os.path.join(root, n + ".npz"), allow_pickle=True))
def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf")); fig.savefig(os.path.join(OUT, name + ".png"))
    print("wrote", name)

# ------------------------------------------------------------------ Fig 1
def mmca_curve(P, lams, A, B):
    gp, gr = gamma_from_omega(P['om'], P['eta'], CHI)
    out = []
    for l in lams:
        av = awareness_fp(A, l, P['delta'], tol=1e-11, itmax=60000)
        out.append(theta_and_bc(A, B, av, l, P['delta'], P['kap'], P['mu'], gp, gr, g_exponential)[1])
    return np.array(out)

def fine_table(reg):
    d = L(f"b4{reg}"); rows = []
    for i in range(10):
        if f"betasf_{i}" not in d: continue
        surv = np.concatenate([d[k] for k in d if k.startswith(f"survf_{i}_")], axis=1)
        b50, lo, hi = _logistic_fit(d[f"betasf_{i}"], surv)
        rows.append((float(d[f"lam_{i}"]), float(d[f"bc_{i}"]), b50, lo, hi))
    return np.array(rows)

def fig1():
    N = 10000
    A, B = er_sparse(N, 7, 101), er_sparse(N, 6, 102)          # same nets as phase1_mc._nets
    LamA = float(abs(sp.linalg.eigs(A.asfptype(), k=1, return_eigenvectors=False)[0]))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.8), gridspec_kw=dict(width_ratios=[1.25, 1]))
    for P, reg, col, lab in ((UPAR, "u", "C0", r"U regime ($\omega=0.95,\ \kappa=1$)"),
                             (IUPAR, "iu", "C3", r"inverted-U regime ($\omega=0.75,\ \kappa=0$)")):
        lcA = P['delta'] / LamA
        lams = np.unique(np.r_[np.linspace(0.6, 0.98, 5), np.linspace(1.0, 1.5, 21),
                               np.geomspace(1.55, 60, 25)] * lcA)          # dense just above lambda_c^A
        lams = lams[lams <= 1.0]
        y = mmca_curve(P, lams, A, B)
        ax1.plot(lams / lcA, y, "-", color=col, lw=1.4, label=lab + ": MMCA")
        T = fine_table(reg)
        yerr = np.vstack([T[:, 2] - T[:, 3], T[:, 4] - T[:, 2]])
        ax1.errorbar(T[:, 0] / lcA, T[:, 2], yerr=yerr, fmt="o", ms=4, color=col, mfc="white",
                     capsize=2, lw=1, label="MC ($N=10^4$, 100 real., 95% CI)")
    ax1.set_xscale("log"); ax1.set_xlabel(r"$\lambda/\lambda_c^{A}$"); ax1.set_ylabel(r"$\beta_c$")
    ax1.axvline(1, color="0.7", lw=0.8, ls=":")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=8)
    ax1.text(0.02, 0.93, "(a)", transform=ax1.transAxes)

    d = L("phase"); S, oms, kaps = d["S"], d["oms"], d["kaps"]
    cmap = ListedColormap(["#BBBBBB", "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7"])  # Okabe-Ito
    norm = BoundaryNorm(np.arange(-0.5, 6.5, 1), cmap.N)
    im = ax2.pcolormesh(oms, kaps, S, cmap=cmap, norm=norm, shading="nearest")
    cb = fig.colorbar(im, ax=ax2, ticks=range(6), fraction=0.046, pad=0.03)
    cb.ax.set_yticklabels([SHAPE_NAMES[k] for k in range(6)], fontsize=7)
    ax2.set_xlabel(r"withdrawable share $\omega$"); ax2.set_ylabel(r"disclosure rate $\kappa$")
    ax2.text(0.02, 0.92, "(b)", transform=ax2.transAxes, color="w")
    fig.tight_layout(); save(fig, "fig1_main")

# ------------------------------------------------------------------ Fig 2
def curve(name):
    d = L(name); surv = np.concatenate([d[k] for k in sorted(d) if k.startswith("surv_")], axis=1)
    y = surv.mean(1); se = np.sqrt(y * (1 - y) / surv.shape[1])
    return d["betas"] / float(d["bc"]), y, se, surv.shape[1]

def fig2():
    q = L("qs"); bq = q["betas"] / float(q["bc"])
    rho = np.array([float(q[f"rho_{j}"]) for j in range(12)])
    chi = np.array([float(q[f"chi_{j}"]) for j in range(12)])
    jj = int(np.argmax(rho > 0.05)); bsn = (bq[jj-1], bq[jj])
    fig, axs = plt.subplots(1, 3, figsize=(11.0, 3.8))
    ax = axs[0]
    ax.plot(bq, rho, "o-", color="C3", ms=4, label=r"$\rho_{\rm QS}$")
    ax.set_xlabel(r"$\beta/\beta_c$"); ax.set_ylabel(r"quasistationary prevalence $\rho_{\rm QS}$")
    ax.axvspan(*bsn, color="0.85", lw=0, label=r"$\beta_{\rm sn}$ (persistence edge)")
    ax.axvline(1, color="k", lw=0.8, ls="--", label=r"MMCA $\beta_c$")
    ax2 = ax.twinx(); ax2.semilogy(bq, chi, "s--", color="0.4", ms=3, lw=0.8)
    ax2.set_ylabel(r"$\mathcal{X}$ (Ferreira et al. 2012)", color="0.4")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=8)
    ax.text(0.03, 0.9, "(a)", transform=ax.transAxes)

    ax = axs[1]
    for name, col, lab in (("onset_bi", "C3", rf"bistable ($\kappa=1,\ \gamma_p={_GP2:.1f},\ \gamma_r={_GR2:.1f}$)"),
                           ("nuc_k0", "C0", r"$\kappa=0$ twin"),
                           ("onset_ctrl", "0.4", r"control ($\gamma_r=3$)")):
        x, y, se, n = curve(name)
        ax.errorbar(x, y, yerr=se, fmt="o-", ms=3, lw=1, capsize=1.5, color=col, label=lab)
    ax.axvline(1, color="k", lw=0.8, ls="--"); ax.axvspan(*bsn, color="0.85", lw=0)
    ax.set_xlabel(r"$\beta/\beta_c$"); ax.set_ylabel(r"single-seed invasion probability")
    ax.set_xlim(0.45, 2.45)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, frameon=False, fontsize=8)
    ax.text(0.03, 0.9, "(b)", transform=ax.transAxes)

    ax = axs[2]
    x, y, se, n = curve("nuc_big")
    ax.errorbar(x, y, yerr=se, fmt="s-", ms=4, color="C3", capsize=2, label=r"2% seed ignition")
    xb, yb, seb, _ = curve("onset_bi")
    ax.plot(xb, yb, "o:", ms=3, color="C3", mfc="white", label="single-seed invasion")
    ax.axvspan(*bsn, color="0.85", lw=0, label=r"$\beta_{\rm sn}$ (QS)")
    ax.axvline(1, color="k", lw=0.8, ls="--", label=r"MMCA $\beta_c$")
    ax.set_xlim(0.42, 1.12); ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel(r"$\beta/\beta_c$"); ax.set_ylabel("probability")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=8)
    ax.text(0.03, 0.9, "(c)", transform=ax.transAxes)
    fig.tight_layout(); save(fig, "fig2_bistability")

# ------------------------------------------------------------------ Fig 3
def fig3():
    q = L("qs"); N = 10000; bq = q["betas"] / float(q["bc"])
    panels = [(q[f"hist_{j}"], bq[j]) for j in (1, 2, 3, 4)]
    if os.path.exists(os.path.join(RES2, "qs_fine.npz")):        # inserted coexistence runs
        qf = L("qs_fine")
        fine = sorted([(float(qf[f"frac_{j}"]), qf[f"hist_{j}"]) for j in range(5) if f"hist_{j}" in qf])
        panels = [panels[1]] + [(h, f) for f, h in fine] + [panels[2]]
    npan = len(panels); ncol = 4 if npan > 4 else npan; nrow = int(np.ceil(npan / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(2.7 * ncol, 2.6 * nrow), sharey=True, squeeze=False)
    axs = axs.ravel()
    for ax in axs[npan:]: ax.axis("off")
    for ax, (hist, bfrac) in zip(axs, panels):
        h = np.asarray(hist, float); n = np.arange(len(h))
        edges = np.unique(np.round(np.geomspace(1, 8000, 45)).astype(int)); edges = np.r_[0, edges]
        c, _ = np.histogram(n, bins=edges, weights=h / h.sum())
        w = np.diff(edges); ctr = 0.5 * (edges[1:] + edges[:-1])
        ax.step(ctr / N, c / w * N, where="mid", color="C3", lw=1.2)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(5e-5, 0.9)
        ax.set_title(rf"$\beta/\beta_c={bfrac:.2f}$", fontsize=9)
        ax.set_xlabel(r"$\rho$")
    for k in range(0, npan, ncol): axs[k].set_ylabel(r"$\bar P(\rho)$")
    fig.tight_layout(); save(fig, "fig3_qs_hist")

# ------------------------------------------------------------------ Fig 4
def fig4():
    c = L("calib"); t = L("ct")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.6))
    y = c["surv"].mean(1); ax1.plot(c["betas"], y, "o-", ms=4, color="C0", label="MC survival (RRG, $k_0=10$)")
    for v, lab, ls in ((float(c["r_qmf"]), "QMF/MMCA", ":"), (float(c["r_cai"]), "Cai et al. 2014", "--"),
                       (float(c["b_mc"]), "MC fit", "-")):
        ax1.axvline(v, ls=ls, color="0.3", lw=1, label=f"{lab}: {v:.4f}")
    ax1.set_xlabel(r"$\beta$"); ax1.set_ylabel("survival probability")
    ax1.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2); ax1.set_ylim(-0.05, 1.05)
    ax1.text(0.03, 0.9, "(a)", transform=ax1.transAxes)
    dts, rhos = t["dts"], t["rhos"]
    ax2.bar([r"$\Delta t=1$", r"$\Delta t=1/4$"], [float(t["bc_dt1"]), float(t["bc_dt025"])],
            color=["C0", "C1"], width=0.5)
    ax2.axhline(float(t["bc"]), color="k", ls="--", lw=0.8, label=r"MMCA $\beta_c$")
    ax2.set_ylabel(r"MC invasion threshold")
    ax2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ax2.set_ylim(0, 0.056)
    ax2.text(0.03, 0.9, "(b)", transform=ax2.transAxes)
    ax2.set_title(rf"ratio $= {float(t['bc_dt025'])/float(t['bc_dt1']):.3f}$", fontsize=9)
    fig.tight_layout(); save(fig, "fig4_calib_ct")

if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4()
