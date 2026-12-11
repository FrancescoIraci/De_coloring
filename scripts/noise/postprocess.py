"""Everything after the SPNA runs of one pulsar, driven by config/burnin.json
(burn-in per dataset/model) and config/pulsars.json (solar_wind: the
uncorrected datasets use rnonly_sw/dmrn_sw). Steps, in order:

  posteriors  plot_posteriors.py per run          -> results/runs/<dataset>/<pulsar>/<model>/
  corners     joint RN+DM corners, per set (combined/highfreq/lofaronly):
              DM+RN uncorrected vs RN only corrected, DM+RN uncorrected vs
              DM+RN corrected               -> results/compare/<pulsar>/<set>_*.pdf
  gp          GP reconstructions (run_gp_timeseries.sh) per run
  rn          red-noise reconstructions of those three runs, one plot per set
                                            -> results/compare/<pulsar>/rn_timeseries_<set>.pdf

Only runs listed in config/burnin.json are used, and a comparison is skipped
when one of its runs is missing, so the same script works for every pulsar.
The first three steps need the chains (samples/), so run it on the cluster,
from the repo root, e.g. under nohup:

    nohup python scripts/noise/postprocess.py --pulsar J1012+5307 \
        > logs/postprocess_J1012+5307.log 2>&1 &

    python scripts/noise/postprocess.py --pulsar J1012+5307 --steps corners rn

The DM(t) plot (compare_dm_timeseries.py: LOFAR epoch-wise DM and its GP vs
the DM GP of the runs) needs sklearn and data/derived/, so it is made locally.
"""
import os
import sys
import json
import argparse
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
STEPS = ("posteriors", "corners", "gp", "rn")

C, U = "combined_corrected", "combined_uncorrected"
HF, HFU = "highfreq_corrected", "highfreq_uncorrected"
LO, LOU = "lofaronly_corrected", "lofaronly_uncorrected"

# name -> runs (dataset, kind); "dm"/"rn" become dmrn/rnonly, or the *_sw
# models on the uncorrected datasets of a solar-wind pulsar
#   <set>_dmrnU_vs_rnonlyC: DM+RN on the uncorrected data vs RN only on the
#                           corrected data (does the correction replace the DM GP?)
#   <set>_dmrnU_vs_dmrnC:   DM+RN on both (how much DM GP is left after correction?)
CORNERS = {}
for _s in ("combined", "highfreq", "lofaronly"):
    CORNERS[f"{_s}_dmrnU_vs_rnonlyC"] = [(f"{_s}_uncorrected", "dm"), (f"{_s}_corrected", "rn")]
    CORNERS[f"{_s}_dmrnU_vs_dmrnC"] = [(f"{_s}_uncorrected", "dm"), (f"{_s}_corrected", "dm")]

# red-noise reconstructions (plain RN, no residual panels), one per set:
# the three runs of the corners above together
RN_TIMESERIES = {
    _s: [(f"{_s}_uncorrected", "dm"), (f"{_s}_corrected", "rn"), (f"{_s}_corrected", "dm")]
    for _s in ("combined", "highfreq", "lofaronly")
}


def model_name(dataset, kind, solar_wind):
    base = "rnonly" if kind == "rn" else "dmrn"
    return f"{base}_sw" if solar_wind and dataset.endswith("_uncorrected") else base


def run(cmd, failures):
    print("\n$ " + " ".join(cmd), flush=True)
    if subprocess.run(cmd, cwd=REPO).returncode != 0:
        failures.append(" ".join(cmd))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pulsar", required=True)
    ap.add_argument("--steps", nargs="+", choices=STEPS, default=list(STEPS))
    ap.add_argument("--python", default=sys.executable,
                    help="interpreter for the plotting scripts (default: this one)")
    args = ap.parse_args()

    psr = args.pulsar
    burnin = json.load(open(os.path.join(REPO, "config", "burnin.json"))).get(psr)
    if not burnin:
        raise SystemExit(f"{psr}: no entry in config/burnin.json -- look at the ll_trace.pdf "
                         "of each run (plot_posteriors.py) and add the burn-in first")
    sw = json.load(open(os.path.join(REPO, "config", "pulsars.json")))[psr].get("solar_wind", False)
    runs = {(ds, m): b for ds, models in burnin.items() for m, b in models.items()}

    def resolve(spec):
        """[(dataset, kind)] -> [(dataset, model, burn)], or None if a run is missing."""
        out = []
        for ds, kind in spec:
            m = model_name(ds, kind, sw)
            if (ds, m) not in runs:
                return None
            out.append((ds, m, runs[(ds, m)]))
        return out

    py, noise = args.python, os.path.join("scripts", "noise")
    outdir = os.path.join("results", "compare", psr)
    os.makedirs(os.path.join(REPO, outdir), exist_ok=True)
    failures = []

    if "posteriors" in args.steps:
        for (ds, m), b in sorted(runs.items()):
            run([py, os.path.join(noise, "plot_posteriors.py"), "--samples_dir", f"samples/{ds}",
                 "--model", m, "--pulsar", psr, "--burn_epochs", str(b)], failures)

    if "corners" in args.steps:
        for name, spec in CORNERS.items():
            r = resolve(spec)
            if r is None:
                print(f"\n[skip] corner {name}: a run is missing from config/burnin.json")
                continue
            run([py, os.path.join(noise, "compare_posteriors.py"), "--pulsar", psr, "--joint",
                 "--out", os.path.join(outdir, f"{name}.pdf"),
                 "--runs", *[f"{ds}:{m}:{b}" for ds, m, b in r]], failures)

    if "gp" in args.steps:
        for (ds, m), b in sorted(runs.items()):
            run([os.path.join(noise, "run_gp_timeseries.sh"), ds, m, psr, "--burn_epochs", str(b)],
                failures)

    if "rn" in args.steps:
        for name, spec in RN_TIMESERIES.items():
            r = resolve(spec)
            if r is None:
                print(f"\n[skip] rn_timeseries {name}: a run is missing from config/burnin.json")
                continue
            run([py, os.path.join(noise, "compare_rn_timeseries.py"), "--pulsar", psr,
                 "--raw", "--no_residuals", "--out", os.path.join(outdir, f"rn_timeseries_{name}.pdf"),
                 "--runs", *[f"{ds}:{m}" for ds, m, _ in r]], failures)

    print("\n" + ("FINITO" if not failures else f"FINITO with {len(failures)} failure(s):"))
    for f in failures:
        print("  " + f)


if __name__ == "__main__":
    main()
