#!/usr/bin/env python3
"""
Build a feather from an existing dataset restricted to an MJD window, with
the timing model refit on the cut data -- e.g. to test how much the edges
of the time span drive a noise-analysis result.

Same steps make_feathers_matched.py applies to every other dataset, on an
already-built par+tim pair instead of the raw data: filter each leaf tim to
[MJD_LO, MJD_HI], drop JUMPs left with no TOAs, refit every fit=1 parameter
(refit_par.py), build the feather (make_feathers.py --build-one) -- twice in
independent subprocesses, accepted only when the lowest residual std is
reproduced (dm_correction_pipeline.build_feather_consensus), against the
tempo2/libstempo instability. The DM(t) correction is NOT
redone: the cut TOAs keep exactly the correction they had, so the only
difference from the parent dataset is which TOAs are in it.

Called by make_feathers_matched.py for every pulsar with an mjd_window in
config/pulsars.json (window taken from there unless --mjd is given). Reads
data/derived/<pulsar>/, writes data/feathers/<dataset>/<pulsar>. By hand,
local igwn-py38-feathers env:
    conda run -n igwn-py38-feathers --no-capture-output \\
        python scripts/pipeline/make_feather_mjdcut.py --pulsar J1012+5307 --dataset lofaronly_corrected
"""
import argparse
import json
import os
import subprocess
import sys

import dm_correction_pipeline as dmcp
from make_feathers_matched import build_matched_tim

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def build_checked(parfile, timfile, outpath):
    cmd = [sys.executable, os.path.join(HERE, "make_feathers.py"), "--build-one",
           parfile, timfile, outpath]
    return dmcp.build_feather_consensus(cmd, outpath, tag="mjdcut")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pulsar", required=True)
    ap.add_argument("--dataset", default="lofaronly_corrected",
                    choices=["lofaronly_corrected", "highfreq_corrected", "combined_corrected",
                             "lofaronly_uncorrected", "highfreq_uncorrected", "combined_uncorrected"],
                    help="which matched dataset to cut (its par/tim under data/derived/<pulsar>/)")
    ap.add_argument("--mjd", nargs=2, type=float, default=None,
                    help="window (default: the pulsar's mjd_window in config/pulsars.json)")
    ap.add_argument("--maxobs", type=int, default=30000)
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(REPO, "config", "pulsars.json")))[args.pulsar]
    lo, hi = args.mjd or cfg["mjd_window"]
    tag = f"mjd{lo:.0f}-{hi:.0f}"
    work = os.path.join(REPO, "data", "derived", args.pulsar)
    s = os.path.splitext(cfg["inputs"]["par"])[0]   # stem make_feathers_matched.py named its files with
    sources = {  # same par/tim pairs make_feathers_matched.py builds each dataset from
        "lofaronly_corrected": (f"{s}.forfeather.lofaronly.clean.par",
                                f"matched_correction/{args.pulsar}_lofaronly_corrected.tim"),
        "highfreq_corrected": (f"{s}.forfeather.highfreq.clean.par",
                               f"matched_correction/{args.pulsar}_highfreq_corrected.tim"),
        "combined_corrected": (f"{s}.forfeather.combined.clean.par",
                               f"matched_correction/{args.pulsar}_dmcorrected.tim"),
        "lofaronly_uncorrected": (f"{s}.lofaronly_uncorrected.clean.par",
                                  f"matched_correction/{args.pulsar}_lofaronly_original.tim"),
        "highfreq_uncorrected": (f"{s}.highfreq_uncorrected.clean.par",
                                 f"matched_correction/{args.pulsar}_highfreq_original.tim"),
        "combined_uncorrected": (f"{s}.matched_full.feather.par",
                                 f"{s}_matched_full.tim"),
    }
    par_name, tim_name = sources[args.dataset]
    par, tim = os.path.join(work, par_name), os.path.join(work, tim_name)

    cut_tim = os.path.join(work, f"{args.pulsar}_{args.dataset}_{tag}.tim")
    kept, dropped = build_matched_tim(dmcp._find_leaf_tim_paths(tim), lo, hi,
                                      os.path.join(work, "matched_tims", f"{args.dataset}_{tag}"),
                                      cut_tim)
    print(f"[mjdcut] {args.pulsar} {args.dataset}: kept {kept} TOAs, dropped {dropped} "
          f"outside MJD {lo:.0f}-{hi:.0f}", flush=True)

    stem = os.path.join(work, os.path.splitext(par_name)[0] + f".{tag}")
    clean_par = stem + ".par"
    n_jumps = dmcp.strip_orphaned_jumps(par, cut_tim, clean_par)
    if n_jumps:
        print(f"[mjdcut] dropped {n_jumps} orphaned JUMP(s)", flush=True)
    frozen = dmcp.freeze_redundant_jump(clean_par, cut_tim)
    if frozen:
        print(f"[mjdcut] every TOA is JUMPed: fixed JUMP {frozen} (reference station)", flush=True)
    refit_par = stem + ".refit.par"
    subprocess.run([sys.executable, os.path.join(HERE, "refit_par.py"),
                    clean_par, cut_tim, refit_par, str(args.maxobs)], check=True)

    out = os.path.join(REPO, "data", "feathers", args.dataset, args.pulsar)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    std = build_checked(refit_par, cut_tim, out)
    print(f"[mjdcut] done -> {out} (residual std {std:.3f} us)", flush=True)


if __name__ == "__main__":
    main()
