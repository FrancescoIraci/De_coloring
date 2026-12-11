"""DM(t) of one pulsar: what LOFAR measured, what the noise runs find.

Top panel: the epoch-wise DM measured from LOFAR (DMts.npy, grey points) and
the Matern-3/2 GP fitted to it -- the curve the TOAs were corrected with --
with the DM GP reconstructed from the noise runs on the UNCORRECTED data
(dmrn, or dmrn_sw for solar-wind pulsars) of the three datasets on top.
Bottom panel: the DM GP of the runs on the CORRECTED data, i.e. what is left
after the correction.

Top panel only, a quadratic in time is removed from every curve separately:
the epoch-wise DM is the total DM (secular drift included), while in the runs
DM, DM1 and DM2 are in the (marginalized) timing model, so the quadratic part
of their DM GP is not set by the data. The bottom panel compares runs with
the same timing model and shows the raw reconstructions.
For solar-wind pulsars the epoch-wise DM also contains the solar wind, which
the *_sw runs model separately (not in their DM GP).

Local (needs sklearn and data/derived/<pulsar>/matched_correction/DMts.npy),
after the gp_timeseries.npz of the runs have been copied to results/runs/:

    /opt/anaconda3/bin/python3 scripts/noise/compare_dm_timeseries.py --pulsar J1012+5307
"""
import os
import sys
import json
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_posteriors import case_style  # noqa: E402

DAY = 86400.0
K_DM = 4.148808e3   # standard dispersion constant: delay[s] = K_DM * DM[pc/cm^3] / freq[MHz]^2
EW_COLOR = "#000000"  # neutral: in the palette every hue already means a dataset
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _fit_epochwise_gp(mjd, dm_val, dm_err, max_dm_err=1.0, sigma_clip=5.0):
    """Byte-for-byte copy of dm_correction_pipeline.py's fit_gp()/_fit_one_gp()
    -- duplicated (not imported) so this script stays import-able without
    libstempo/tempo2; see module docstring. Keep in sync if the pipeline's
    GP ever changes."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

    mask = np.isfinite(dm_val) & (dm_err < max_dm_err)
    mjd, dm_val, dm_err = mjd[mask], dm_val[mask], dm_err[mask]
    order = np.argsort(mjd)
    mjd, dm_val, dm_err = mjd[order], dm_val[order], dm_err[order]

    t0 = mjd.min()
    t = (mjd - t0).reshape(-1, 1)
    y_mean = dm_val.mean()
    y = dm_val - y_mean

    def _fit_one(t, y, dm_err):
        kernel = ConstantKernel(1e-4, (1e-12, 10)) * Matern(length_scale=100.0, length_scale_bounds=(1.0, 1e5), nu=1.5) \
                 + WhiteKernel(noise_level=1e-8, noise_level_bounds=(1e-12, 1e-1))
        gp = GaussianProcessRegressor(kernel=kernel, alpha=dm_err**2, n_restarts_optimizer=10,
                                       normalize_y=False, random_state=0)
        gp.fit(t, y)
        return gp

    gp = _fit_one(t, y, dm_err)
    pred_mean, pred_std = gp.predict(t, return_std=True)
    z = (y - pred_mean) / np.sqrt(dm_err**2 + pred_std**2)
    keep = np.abs(z) < sigma_clip
    if (~keep).sum():
        t, y, dm_err = t[keep], y[keep], dm_err[keep]
        gp = _fit_one(t, y, dm_err)

    def predict(mjd_query):
        tq = (np.asarray(mjd_query) - t0).reshape(-1, 1)
        mean, std = gp.predict(tq, return_std=True)
        return mean + y_mean, std

    return predict


def detrend(t, y):
    """y minus its best-fit quadratic in t (what DM, DM1, DM2 absorb)."""
    return y - np.polyval(np.polyfit(t - t.mean(), y, 2), t - t.mean())


def load_dmgp(runs_base, dataset, model, pulsar, detrended=True):
    """(t_mjd, q16, q50, q84) of a run's DM GP in pc/cm^3, or None."""
    path = os.path.join(runs_base, dataset, pulsar, model, "gp_timeseries.npz")
    if not os.path.exists(path):
        print(f"  [skip] {dataset}:{model} -- no {path}")
        return None
    d = np.load(path)
    if "dmgp_q50" not in d.files:
        print(f"  [skip] {dataset}:{model} -- no DM GP in {path}")
        return None
    to_dm = (1e-6) * float(d["fref"]) ** 2 / K_DM
    t = d["t_mjd"]
    o = np.argsort(t)
    t = t[o]
    q16, q50, q84 = (d[f"dmgp_{q}"][o] * to_dm for q in ("q16", "q50", "q84"))
    if not detrended:
        return t, q16, q50, q84
    trend = q50 - detrend(t, q50)          # same polynomial for the whole band
    return t, q16 - trend, q50 - trend, q84 - trend


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pulsar", required=True)
    ap.add_argument("--runs_base", default=os.path.join("results", "runs"))
    ap.add_argument("--out", default=None,
                    help="default: results/compare/<pulsar>/dm_timeseries.pdf")
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(REPO, "config", "pulsars.json")))[args.pulsar]
    dm_unc = "dmrn_sw" if cfg.get("solar_wind") else "dmrn"
    sets = ("lofaronly", "combined", "highfreq")

    dmts_path = os.path.join("data", "derived", args.pulsar, "matched_correction", "DMts.npy")
    if not os.path.exists(dmts_path):
        raise SystemExit(f"not found: {dmts_path} (built locally by make_feathers_matched.py)")
    dmts = np.load(dmts_path)
    t_ew, dm_ew, err_ew = dmts[:, 0], dmts[:, 1], dmts[:, 2]
    ok = np.isfinite(dm_ew)
    t_ew, dm_ew, err_ew = t_ew[ok], dm_ew[ok], err_ew[ok]
    mjd_window = cfg.get("mjd_window")
    if mjd_window:   # same window as the feathers
        w = (t_ew >= mjd_window[0]) & (t_ew <= mjd_window[1])
        t_ew, dm_ew, err_ew = t_ew[w], dm_ew[w], err_ew[w]

    predict = _fit_epochwise_gp(t_ew, dm_ew, err_ew)
    tg = np.linspace(t_ew.min(), t_ew.max(), 1500)
    ew_mean, ew_std = predict(tg)
    poly = np.polyfit(tg - tg.mean(), ew_mean, 2)          # one quadratic for points and GP
    ew_mean_d = ew_mean - np.polyval(poly, tg - tg.mean())
    dm_ew_d = dm_ew - np.polyval(poly, t_ew - tg.mean())
    show = err_ew < np.percentile(err_ew, 95)               # hide the noisiest epochs (still in the GP)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8.5), sharex=True,
                                   gridspec_kw=dict(height_ratios=(3, 2), hspace=0.08))
    ax1.errorbar(t_ew[show], dm_ew_d[show], yerr=err_ew[show], fmt=".", ms=2.5, lw=0.4,
                 color="0.65", alpha=0.6, zorder=1, label="epoch-wise DM (LOFAR)")
    ax1.fill_between(tg, ew_mean_d - ew_std, ew_mean_d + ew_std, color=EW_COLOR, alpha=0.18, lw=0, zorder=2)
    ax1.plot(tg, ew_mean_d, color=EW_COLOR, lw=1.6, zorder=3, label="GP used for the correction")

    for ax, status, model in ((ax1, "uncorrected", dm_unc), (ax2, "corrected", "dmrn")):
        for ds in sets:
            r = load_dmgp(args.runs_base, f"{ds}_{status}", model, args.pulsar,
                          detrended=(ax is ax1))
            if r is None:
                continue
            t, q16, q50, q84 = r
            color, label, _ = case_style((f"{ds}_{status}", model), 0)
            ax.fill_between(t, q16, q84, color=color, alpha=0.25, lw=0, zorder=4)
            ax.plot(t, q50, color=color, lw=1.4, zorder=5, label=f"DM GP: {label}")
        ax.axhline(0, color="k", lw=0.5, alpha=0.4)
        ax.set_ylabel(r"$\Delta$DM [pc cm$^{-3}$]")
        ax.legend(fontsize=8.5, loc="upper left", ncol=2 if ax is ax1 else 3, framealpha=0.9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    lo, hi = (ew_mean_d - ew_std).min(), (ew_mean_d + ew_std).max()   # scale on the curves:
    pad = 0.6 * (hi - lo)                                              # single epochs scatter far wider
    ax1.set_ylim(lo - pad, hi + pad)
    ax1.set_title("LOFAR epoch-wise DM and its GP vs the DM GP of the uncorrected runs "
                  "(quadratic in time removed from each curve)",
                  fontsize=10.5, loc="left")
    ax2.set_title("DM GP of the corrected runs (what is left after the correction), raw",
                  fontsize=10.5, loc="left")
    ax2.set_xlabel("MJD")
    fig.suptitle(f"{args.pulsar}: DM(t)",
                 fontsize=13, fontweight="bold", y=0.96)

    out = args.out or os.path.join("results", "compare", args.pulsar, "dm_timeseries.pdf")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
