#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase2_config.py -- v2 revision: MICROFOUNDED bistable configuration.

Replaces the (gamma_p=1, gamma_r=20) configuration, which lies outside
Appendix A (gamma_p=1 <=> omega=0 <=> gamma_r=0), by a point generated
from the global game:  omega=0.7, eta=40  ->  gamma_p=0.30, gamma_r=23.33
(chi = chi_of(1.2) = 0.833, z=0).  Everything else unchanged
(lambda=0.04 < lambda_c^A, delta=0.5, kappa=1, mu=0.1, exponential g).

Import this module BEFORE running any phase1_* command; it patches BI in
place so that phase1_mc / phase1_dual2 / phase1_onset / phase1_nuc /
phase1_qs_fine all use the new configuration and write to a separate
results directory (phase2_results/) so v1 data is preserved.

Usage:  python3 phase2_config.py <phase1 command line>
   e.g. python3 phase2_config.py phase1_mc.py qs 3
        python3 phase2_config.py phase1_onset.py bi 0
"""
import sys, os, runpy
from panic_contagion import gamma_from_omega, chi_of

OMEGA, ETA = 0.7, 40.0
CHI = chi_of(1.2)
GP, GR = (float(x) for x in gamma_from_omega(OMEGA, ETA, CHI))

import phase1_mc as m
m.BI.clear()
m.BI.update(dict(lam=0.04, delta=0.5, kappa=1.0, mu=0.1, gamma_p=GP, gamma_r=GR))
m.RES = "phase2_results"; os.makedirs(m.RES, exist_ok=True)

# make sibling scripts that captured BI/RES at import time see the patched values
NEW = dict(m.BI)   # frozen copy; several modules alias the same BI object
def _patch(modname):
    try:
        mod = __import__(modname)
    except ImportError:
        return
    for attr in ("BI", "BI0", "BI_ORIG"):
        if hasattr(mod, attr):
            d = getattr(mod, attr); d.clear(); d.update(NEW)
    if hasattr(mod, "K0"):
        mod.K0.clear(); mod.K0.update(NEW); mod.K0["kappa"] = 0.0
for name in ("phase1_dual2", "phase1_onset", "phase1_nuc", "phase1_qs_fine"):
    _patch(name)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__); print(f"config: gamma_p={GP:.3f}, gamma_r={GR:.3f}, results -> {m.RES}/")
        sys.exit(0)
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    print(f"[phase2] microfounded config gamma_p={GP:.3f} gamma_r={GR:.3f}; results -> {m.RES}/")
    if os.path.basename(script) == "phase1_mc.py":
        # run_path would re-execute phase1_mc.py in a FRESH namespace (unpatched BI/RES);
        # dispatch directly into the already-patched module instead.
        a = sys.argv[1:]
        cmd = a[0] if a else ""
        if   cmd == "qs":     m.cmd_qs(int(a[1]) if len(a) > 1 else None)
        elif cmd == "dual":   m.cmd_dual()
        elif cmd == "ct":     m.cmd_ct()
        elif cmd == "report": m.cmd_report()
        else: print("phase2 wrapper supports phase1_mc.py commands: qs, dual, ct, report")
    else:
        runpy.run_path(script, run_name="__main__")
