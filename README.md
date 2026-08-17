# Creditor runs and the double-edged role of information in financial contagion on multiplex networks

Code and data for the paper. Everything in the paper — every theorem check,
every figure, every number in every table — is reproduced by the scripts here.

**Model.** A two-layer multiplex of `N` banks. An *information layer* carries
market alertness (UAU dynamics: transmission `lambda`, forgetting `delta`,
disclosure of hidden distress `kappa`); an *exposure layer* carries distress
(SIS dynamics: transmission `beta`, baseline recovery `mu`). Awareness acts on
the exposure layer through two channels: aware sound banks discount their
exposure (`gamma_p`), and the aware creditors of a *publicly* distressed bank
withdraw, lowering its recovery rate to `mu * g(gamma_r * Phi_i)` where `Phi_i`
is the aware share of `i`'s creditors and `g` is the run response. The threshold
of the microscopic Markov chain (MMCA) closure is
`beta_c = 1 / lambda_max(diag(Theta) B^T)` with
`Theta_i = (1-a_i^0) L_i^U + gamma_p a_i^0 L_i^A`.

## Requirements

```
python3 -m pip install -r requirements.txt   # numpy, scipy, matplotlib, sympy
```

Pure Python/NumPy; no compilation, no GPU. Tested on Python 3.11–3.12.

## Quick start

```bash
python3 panic_contagion.py selftest     # ~1 s: numerical check of each theorem
python3 make_figures.py                 # figures, if phase*_results/ are present
bash run_all.sh                         # everything (~20–25 h single-threaded)
```

`run_all.sh` is organised in independent blocks that can be run in parallel
terminals; each block prints what it computes.

## Files

### Core library

| file | contents |
|---|---|
| `panic_contagion.py` | the model: network generators (ER, BA, core–periphery, regular, interlayer-correlation relabelling), the awareness fixed point, lifetimes `L^U, L^A`, the threshold operator and `beta_c`, the full MMCA iteration, the homogeneous scalar reduction, centre-manifold coefficient `B` and closed forms, individual-based Monte Carlo (`mc_run`), and the command-line entry points below. |
| `holes_check.py` | robustness checks that accompany the paper: inverse participation ratio / localisation (`ipr`), the refined `lambda` grid (`grid`), turning-point scans (`turnscan`), shape verification by MC (`shape`, `shape_iu`), the 2-cycle check (`cycle`), and the sign-reversal experiment behind Table 3 (`rescue`). |

Commands: `python3 panic_contagion.py {selftest,threshold,shapes,bifurcation,coefficient,montecarlo,hysteresis_mc,topology,delta_window,figures}`
and `python3 holes_check.py {ipr,grid,turnscan,shape,shape_iu,bistable,thr,cycle,rescue}`.

### Monte Carlo campaign

| file | what it produces |
|---|---|
| `phase1_mc.py` | the main MC driver: invasion thresholds on coarse grids (`b4u`, `b4iu`), quasistationary sweeps (`qs`), single-layer calibration against Cai et al. (`calib`), the `(kappa, omega)` phase diagram (`phase`), the time-step consistency check (`ct`), summary (`report`). |
| `phase1_refine.py` | fine-grid re-measurement of each threshold with non-degenerate bootstrap intervals (Fig. 1a). |
| `phase1_qs_fine.py` | quasistationary runs *inside* the persistence edge, resolving the two-phase distribution (Fig. 3). |
| `phase1_dual2.py` | single-seed invasion (as opposed to persistence), Sec. 9.3(c). |
| `phase1_onset.py` | single-seed onset for the bistable configuration and its suppression-only control. |
| `phase1_nuc.py` | the two nucleation controls: the `kappa = 0` twin, and ignition from a 2 % seed. |
| `phase2_config.py` | wrapper that switches the bistable configuration to the microfounded point (`omega = 0.7`, `s = 1/40` → `gamma_p = 0.30`, `gamma_r = 23.3`) and redirects output to `phase2_results/`. Prefix any `phase1_*` command with it. |
| `phase2_extra.py` | extra `lambda` points for the U regime, network-ensemble dispersion, and metastability on a core–periphery exposure layer. |
| `phase3_bridge.py` | the overlap band `lambda > lambda_c^A`, where background awareness is present; `LAMFAC` selects the multiple of `lambda_c^A`. |
| `phase4_fss.py` | finite-size scaling of the persistence and ignition edges (`N` = 2500 … 20000) and ten further network realisations at the turning points. |
| `make_figures.py` | Figures 1–4 from the saved `.npz` results. |

### Independent verification

`verification/vcore*.py` re-implement the MMCA map, the threshold operator and
the lifetime formulas **from the model definition in the paper**, without
importing `panic_contagion.py`, and check: probability conservation, the exact
closure of the awareness layer, the threshold against a numerically
differentiated Jacobian of the independent implementation, the lifetime
formulas against a direct absorbing-chain solve, the degeneration ladder,
monotonicity of `beta_c` in `kappa`, the sign-reversal prediction, the shape
regimes, the forward/backward criteria and the `gamma_r*` closed form,
interlayer-correlation reversal, and core–periphery localisation.

## Reproducibility

* **Seeds.** Every network and every Monte Carlo run is generated from a seed
  written in the source (e.g. the ER layers of the main experiments come from
  seeds 101/102, the bistable configuration from 21/22, the interlayer
  correlation study from 3/4). Re-running a command reproduces its output
  bit-for-bit on the same NumPy version.
* **Outputs.** Results accumulate incrementally in `phase*_results/*.npz`; any
  command can be interrupted and re-run, and independent chunks can be
  computed in parallel without collision. Figures are written to `AMC_Figs/`.
* **Conventions.** The MMCA map evaluates the run exposure at the beginning of
  a step; the simulator uses post-information labels. The two agree at the
  disease-free equilibrium and, as reported in the paper, give the same
  bifurcation structure. Recovery/reinfection follows the "without
  reinfection" convention of Gómez et al. (2011), and the contact process is
  the reactive process of Gómez et al. (2010).

## Cost

`selftest` is instantaneous. A single quasistationary point at `N = 10^4` takes
about a minute; a chunk of 25 Monte Carlo invasion realisations takes 5–10
minutes; the finite-size scan at `N = 20000` is the slowest block. The full
`run_all.sh` is 20–25 h single-threaded and about 4–6 h across six terminals.

## Licence

MIT for the code; the paper text and figures are the author's.
