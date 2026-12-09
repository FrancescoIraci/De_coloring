"""Everything after the SPNA runs of one pulsar, driven by config/burnin.json
(burn-in per dataset/model) and config/pulsars.json (solar_wind: the
uncorrected datasets use rnonly_sw/dmrn_sw). Steps, in order:

  posteriors  plot_posteriors.py per run          -> results/runs/<dataset>/<pulsar>/<model>/
  corners     joint RN+DM corner comparisons      -> results/compare/<pulsar>/<name>.pdf
  gp          GP reconstructions (run_gp_timeseries.sh) per run
  rn          red-noise time-series overlays      -> results/compare/<pulsar>/rn_timeseries_*.pdf

Only runs listed in config/burnin.json are used, and a comparison is skipped
when one of its runs is missing, so the same script works for every pulsar.
The first three steps need the chains (samples/), so run it on the cluster,
from the repo root, e.g. under nohup:

    nohup python scripts/noise/postprocess.py --pulsar J1012+5307 \
        > logs/postprocess_J1012+5307.log 2>&1 &

    python scripts/noise/postprocess.py --pulsar J1012+5307 --steps corners rn

The DM(t) comparison (compare_dm_timeseries.py) needs sklearn and the
epoch-wise DM series in data/derived/, so it is made locally.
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

# name -> runs (dataset, model); "dm"/"rn" become dmrn/rnonly, or the *_sw
# models on the uncorrected datasets of a solar_wind pulsar
CORNERS = {
    "highfreq_rnonly_vs_dmrn":                     [(HF, "rn"), (HF, "dm")],
    "lofaronly_corrected_rnonly_vs_dmrn":          [(LO, "rn"), (LO, "dm")],
    "lofaronly_uncorrected_rnonly_vs_dmrn":        [(LOU, "rn"), (LOU, "dm")],
    "highfreq_uncorrected_rnonly_vs_dmrn":         [(HFU, "rn"), (HFU, "dm")],
    "corrected_dmrn_3way":                         [(HF, "dm"), (LO, "dm"), (C, "dm")],
    "corrected_rnonly_3way":                       [(HF, "rn"), (LO, "rn"), (C, "rn")],
    "rnonly_highfreqU_vs_lofaronlyU_vs_combinedU": [(HFU, "rn"), (LOU, "rn"), (U, "rn")],
    "uncorrected_vs_corrected":                    [(U, "dm"), (C, "dm")],
    "lofaronly_corr_vs_uncorr_dmrn":               [(LO, "dm"), (LOU, "dm")],
    "lofaronly_corr_vs_uncorr_rnonly":             [(LO, "rn"), (LOU, "rn")],
    "highfreq_corr_vs_uncorr_dmrn":                [(HF, "dm"), (HFU, "dm")],
    "highfreq_corr_vs_uncorr_rnonly":              [(HF, "rn"), (HFU, "rn")],
    "rnonly-corrected_vs_dmrn-uncorrected":        [(C, "rn"), (U, "dm")],
    "highfreq_rnonly-corrected_vs_dmrn-uncorrected": [(HF, "rn"), (HFU, "dm")],
    "joint":                                       [(C, "dm"), (HF, "dm"), (LO, "dm"), (C, "rn")],
}

# red-noise time series (plain RN reconstruction, no residual panels)
RN_TIMESERIES = {}
for _m in ("rn", "dm"):
    _label = "rnonly" if _m == "rn" else "dmrn"
    for _ds in ("lofaronly", "highfreq", "combined"):
        RN_TIMESERIES[f"{_ds}_uncorr_vs_corr_{_label}"] = [(f"{_ds}_uncorrected", _m), (f"{_ds}_corrected", _m)]
    RN_TIMESERIES[f"corrected_3way_{_label}"] = [(HF, _m), (C, _m), (LO, _m)]
    RN_TIMESERIES[f"uncorrected_3way_{_label}"] = [(HFU, _m), (U, _m), (LOU, _m)]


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
