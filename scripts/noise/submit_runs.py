"""Submit SPNA runs (run_spna.sh, one SLURM job each) for a list of pulsars,
datasets and model kinds. "rn"/"dm" become rnonly/dmrn, or rnonly_sw/dmrn_sw
on the uncorrected datasets of pulsars with solar_wind: true in
config/pulsars.json. Skipped unless --force: runs whose
samples/<dataset>/<pulsar>/<model>/ already exists (started or finished) and
runs already queued (same job name in squeue). The cluster accepts at most
~100 queued jobs per user: when sbatch refuses, the script stops; run it
again once some jobs have finished and it submits only what is missing.
Run on the cluster from the repo root; --dry-run only prints the commands.

    python scripts/noise/submit_runs.py --dry-run
    python scripts/noise/submit_runs.py --pulsars J0030+0451 J0751+1807 \
        --datasets combined_corrected combined_uncorrected --kinds rn dm
"""
import os
import json
import argparse
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
DATASETS = ["combined_corrected", "combined_uncorrected", "highfreq_corrected",
            "highfreq_uncorrected", "lofaronly_corrected", "lofaronly_uncorrected"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pulsars", nargs="+", default=None,
                    help="default: every pulsar in config/pulsars.json")
    ap.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    ap.add_argument("--kinds", nargs="+", choices=["rn", "dm"], default=["rn", "dm"])
    ap.add_argument("--force", action="store_true", help="submit even if the run directory exists")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = {k: v for k, v in json.load(open(os.path.join(REPO, "config", "pulsars.json"))).items()
           if not k.startswith("_")}
    pulsars = args.pulsars or sorted(cfg)
    unknown = set(pulsars) - set(cfg)
    if unknown:
        raise SystemExit(f"not in config/pulsars.json: {sorted(unknown)}")

    os.makedirs(os.path.join(REPO, "logs"), exist_ok=True)
    try:
        queued = set(subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-O", "Name:300"],
                                    capture_output=True, text=True, check=True).stdout.split())
    except (OSError, subprocess.CalledProcessError):
        queued = set()   # no SLURM here (e.g. a local --dry-run)
    n_sub = n_skip = 0
    for psr in pulsars:
        for ds in args.datasets:
            feather = os.path.join(REPO, "data", "feathers", ds, psr)
            if not os.path.exists(feather):
                print(f"[missing feather] {ds}/{psr}")
                continue
            for kind in args.kinds:
                model = "rnonly" if kind == "rn" else "dmrn"
                if cfg[psr].get("solar_wind") and ds.endswith("_uncorrected"):
                    model += "_sw"
                name = f"spna_{psr}_{ds}_{model}"
                if not args.force and os.path.isdir(os.path.join(REPO, "samples", ds, psr, model)):
                    print(f"[skip, exists]  {ds}/{psr}/{model}")
                    n_skip += 1
                    continue
                if not args.force and name in queued:
                    print(f"[skip, queued]  {ds}/{psr}/{model}")
                    n_skip += 1
                    continue
                cmd = ["sbatch", f"--job-name={name}",
                       f"--output={os.path.join(REPO, 'logs', f'spna_{psr}_{ds}_{model}_%j.log')}",
                       os.path.join(HERE, "run_spna.sh"), ds, model, "--pulsar", psr]
                print(" ".join(cmd))
                if not args.dry_run:
                    res = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
                    if res.returncode != 0:
                        print(res.stderr.strip())
                        print(f"\nsbatch refused the job (queue limit?): stopped after {n_sub} "
                              f"submission(s). Run again later to submit the rest.")
                        return
                    print(res.stdout.strip())
                n_sub += 1
    print(f"\n{'would submit' if args.dry_run else 'submitted'} {n_sub} job(s), skipped {n_skip}")


if __name__ == "__main__":
    main()
