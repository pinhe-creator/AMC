#!/usr/bin/env bash
# Reproduce every number and figure in the paper.
# Total wall time on a laptop: roughly 20-25 h single-threaded; the blocks
# below are independent and can be run in parallel terminals.
set -e

echo "== 0. self-test of the main library (verifies each theorem numerically) =="
python3 panic_contagion.py selftest

echo "== 1. analytic checks: threshold, shapes, bifurcation, coefficient =="
python3 panic_contagion.py threshold
python3 panic_contagion.py bifurcation
python3 panic_contagion.py coefficient
python3 panic_contagion.py delta_window
python3 panic_contagion.py topology          # Sec. 8.1 interlayer correlation (Fig. in text)
python3 holes_check.py rescue                # Table 3 (sign reversal of the disclosure effect)
python3 holes_check.py cycle                 # 2-cycle check (Sec. 9.5)
python3 holes_check.py ipr                   # Sec. 8.2 localisation

echo "== 2. Monte Carlo, Fig. 1(a): coarse then refined grids =="
for reg in b4u b4iu; do for i in 0 1 2 3 4 5; do for c in 0 1 2 3; do
  python3 phase1_mc.py $reg $i $c; done; done; done
for j in 0 1 2 3; do for c in 0 1 2 3; do python3 phase2_extra.py b4u_extra $j $c; done; done
for reg in b4u b4iu; do for i in 0 1 2 3 4 5 6 7 8 9; do for c in 0 1 2 3; do
  python3 phase1_refine.py $reg $i $c 2>/dev/null || true; done; done; done
python3 phase1_refine.py fit

echo "== 3. Fig. 1(b) phase diagram, calibration, time-step check =="
python3 phase1_mc.py phase
python3 phase1_mc.py calib
python3 phase1_mc.py ct

echo "== 4. Figs. 2-3, metastability at the microfounded configuration =="
for j in $(seq 0 11); do python3 phase2_config.py phase1_mc.py qs $j; done
for j in 0 1 2 3 4; do python3 phase2_config.py phase1_qs_fine.py $j; done
for c in 0 1 2 3 4; do python3 phase2_config.py phase1_onset.py bi $c; done
for c in 0 1 2 3 4; do python3 phase2_config.py phase1_onset.py ctrl $c; done
for c in 0 1 2 3 4; do python3 phase2_config.py phase1_nuc.py k0 $c; done
for c in 0 1 2 3;   do python3 phase2_config.py phase1_nuc.py big $c; done
python3 phase2_config.py phase1_onset.py fit
python3 phase2_config.py phase1_nuc.py fit

echo "== 5. network-ensemble dispersion and core-periphery metastability =="
for n in 1 2 3; do for reg in u iu; do python3 phase2_extra.py ensemble $reg $n; done; done
for c in 0 1 2 3; do python3 phase2_extra.py cp_bist $c; done
python3 phase2_extra.py fit

echo "== 6. overlap band (Sec. 9.3) at 1.1 and 1.3 lambda_c^A =="
for LF in 1.1 1.3; do
  for j in $(seq 0 12); do LAMFAC=$LF python3 phase3_bridge.py qs $j; done
  for c in 0 1 2 3;   do LAMFAC=$LF python3 phase3_bridge.py big $c; done
  for c in 0 1 2 3 4; do LAMFAC=$LF python3 phase3_bridge.py onset bi $c; done
  for c in 0 1 2 3 4; do LAMFAC=$LF python3 phase3_bridge.py onset k0 $c; done
  LAMFAC=$LF python3 phase3_bridge.py fit
done

echo "== 7. finite-size scaling and 10 extra networks (Sec. 9.3, 6.2) =="
for N in 2500 5000 10000 20000; do
  for j in $(seq 0 8); do python3 phase4_fss.py qs $N $j; done
  for c in 0 1 2 3;   do python3 phase4_fss.py big $N $c; done
done
for n in $(seq 4 13); do for reg in u iu; do python3 phase4_fss.py ens $reg $n; done; done
python3 phase4_fss.py fit

echo "== 8. figures =="
python3 make_figures.py

echo "== 9. independent verification (re-implements the model from the paper) =="
for f in verification/vcore*.py; do python3 "$f"; done

echo "done -- figures in AMC_Figs/, raw results in phase*_results/"
