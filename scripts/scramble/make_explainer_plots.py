"""
Explanatory plots for the frequency-scrambling test (scramb_dm_claude.py) --
not the test's own output, just visual intuition for what it's doing.

Two figures per pulsar:
  {psr}_residuals_vs_freq.pdf   -- raw residuals against observing frequency
                                    (log-x), the direct diagnostic a chromatic
                                    (nu^-idx) signal would show up in.
  {psr}_scramble_demo.pdf       -- TOA time vs frequency, true assignment next
                                    to one example random permutation: the
                                    actual operation scramb_dm.py performs
                                    niter times per pulsar.

With --freq_mjd: {psr}_freq_vs_mjd_scrambled.pdf, observing frequency
against MJD for the true assignment and for one scramble realization, each
with the frequency histogram on the right.

With --pair LABEL=FEATHER ... (e.g. uncorrected and corrected) instead: one
figure, {--out}, with residuals against the true frequencies (left) and
against one scrambled permutation (right), one row per feather.

Local only, discovery-local env:
    /opt/anaconda3/envs/discovery-local/bin/python3 scripts/scramble/make_explainer_plots.py \
        --feathers 'data/feathers/combined_corrected/*' --psrs J1012+5307 --freq_mjd
"""
import os
import argparse
import glob

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker


def plot_residuals_vs_freq(psr, outpath, seed=0):
    freqs = np.asarray(psr.freqs)
    res_us = np.asarray(psr.residuals) * 1e6
    backends = np.asarray(psr.backend_flags)

    fig, ax = plt.subplots(figsize=(9, 5))
    rng = np.random.default_rng(seed)
    for b in np.unique(backends):
        sel = backends == b
        color = rng.random(3) * 0.75  # muted, but every backend distinguishable
        ax.scatter(freqs[sel], res_us[sel], s=6, alpha=0.5, color=color, linewidths=0)
    ax.set_xscale("log")
    ax.axhline(0, color="k", lw=0.6, alpha=0.4)
    ax.set_xlabel("observing frequency [MHz]")
    ax.set_ylabel(r"residual [$\mu$s]")
    ax.set_title(f"{psr.name}: residuals vs. observing frequency\n"
                 f"({len(np.unique(backends))} backends, {len(freqs)} TOAs, colors = backend)")
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {outpath}")


def plot_scramble_demo(psr, outpath, seed=0, n_examples=16):
    """'Before -> after' for a small, explicit set of example TOAs: each
    one's TRUE observing frequency (left) connected to the frequency it
    gets handed in ONE example scramble (right). One TOA per backend (the
    real test has thousands of TOAs; this keeps it small enough to read),
    and -- to make the example fully self-contained and literally
    checkable -- the permutation shown is drawn only from these N TOAs'
    own frequencies, not the whole dataset's (the real scramb_dm() permutes
    across every TOA in the fit at once; the mechanism is identical, just
    pooling far more TOAs than the handful drawn here).
    """
    freqs = np.asarray(psr.freqs)
    backends = np.asarray(psr.backend_flags)

    # one representative TOA per backend, backends sorted by frequency so
    # the plot's left column reads as a frequency-ordered ladder
    uniq_backends = sorted(np.unique(backends), key=lambda b: np.median(freqs[backends == b]))
    rng = np.random.default_rng(seed)
    idx = [rng.choice(np.where(backends == b)[0]) for b in uniq_backends]
    if len(idx) > n_examples:
        keep = np.linspace(0, len(idx) - 1, n_examples).round().astype(int)
        idx = [idx[i] for i in keep]
    idx = np.array(idx)

    ex_freqs, ex_backends = freqs[idx], backends[idx]
    ex_freqs_scrambled = rng.permutation(ex_freqs)

    fig, ax = plt.subplots(figsize=(8, 7))
    rng_c = np.random.default_rng(0)
    colors = {b: rng_c.random(3) * 0.8 for b in ex_backends}
    for f_true, f_scr, b in zip(ex_freqs, ex_freqs_scrambled, ex_backends):
        c = colors[b]
        ax.plot([0, 1], [f_true, f_scr], color=c, lw=1.3, alpha=0.8, marker="o", ms=6, label=b)

    ax.set_yscale("log")
    ax.set_xlim(-0.3, 1.3)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["true\n(this TOA's real frequency)", "scrambled\n(what it gets handed)"])
    ax.set_ylabel("observing frequency [MHz]")
    ax.set_title(f"{psr.name}: one example scramble, {len(idx)} example TOAs "
                 f"(one per backend)\neach line = one TOA, keeping its own time/residual "
                 f"but a reassigned frequency", fontsize=11)
    # a text label next to every point gets unreadable where several backends
    # cluster at similar frequencies (common for this project's data) -- a
    # side legend (same colors) scales to crowded clusters instead
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8,
              frameon=False, title="backend", title_fontsize=9)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {outpath}")


def epoch_demean(mjd, res, err, gap=1.0):
    """Residuals minus their epoch's inverse-variance weighted mean (epochs:
    TOAs within `gap` days, as in scramb_dm's ECORR quantization). Removes
    whatever is common to the epoch (achromatic red noise), keeps the
    within-epoch frequency dependence."""
    order = np.argsort(mjd)
    out = np.empty_like(res)
    start, t0 = 0, mjd[order[0]]
    for i in range(1, len(order) + 1):
        if i == len(order) or mjd[order[i]] - t0 > gap:
            sel = order[start:i]
            w = 1. / err[sel] ** 2
            out[sel] = res[sel] - np.average(res[sel], weights=w)
            if i < len(order):
                start, t0 = i, mjd[order[i]]
    return out


def plot_residuals_vs_freq_scrambled(psrs, outpath, seed=0, demean=False):
    """Residuals against the true observing frequencies and against ONE
    scramble realization (the same kind of permutation scramb_dm draws),
    one row per (label, psr). Points colored by MJD; black: inverse-variance
    weighted mean in log-frequency bins, where a chromatic trend shows up.
    demean: subtract each epoch's mean first (see epoch_demean)."""
    fig, axes = plt.subplots(len(psrs), 2, figsize=(12, 3.8 * len(psrs)),
                             sharex=True, squeeze=False)
    for row, (label, psr) in zip(axes, psrs):
        freqs = np.asarray(psr.freqs)
        res_us = np.asarray(psr.residuals) * 1e6
        err_us = np.asarray(psr.toaerrs) * 1e6
        mjd = np.asarray(psr.toas) / 86400.
        if demean:
            res_us = epoch_demean(mjd, res_us, err_us)
        freqs_scr = np.random.default_rng(seed).permutation(freqs)
        edges = np.geomspace(freqs.min(), freqs.max() * 1.0001, 25)
        lo, hi = np.percentile(res_us, [1, 99])
        pad = 0.15 * (hi - lo)
        for ax, f, title in ((row[0], freqs, "true frequencies"),
                             (row[1], freqs_scr, "one scramble realization")):
            sc = ax.scatter(f, res_us, s=4, c=mjd, cmap="cividis", alpha=0.6, linewidths=0)
            idx = np.digitize(f, edges) - 1
            fb, mb, eb = [], [], []
            for k in range(len(edges) - 1):
                sel = idx == k
                if sel.sum() < 5:
                    continue
                w = 1. / err_us[sel] ** 2
                fb.append(np.sqrt(edges[k] * edges[k + 1]))
                mb.append(np.average(res_us[sel], weights=w))
                eb.append(1. / np.sqrt(w.sum()))
            ax.errorbar(fb, mb, yerr=eb, fmt="o-", color="k", ms=4, lw=1.2,
                        label="weighted mean per frequency bin")
            ax.axhline(0, color="k", lw=0.6, alpha=0.4)
            ax.set_xscale("log")
            ax.set_xlim(freqs.min() / 1.1, freqs.max() * 1.1)
            ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
            ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_title(f"{label}: {title}", fontsize=10, loc="left")
        row[0].set_ylabel(r"residual $-$ epoch mean [$\mu$s]" if demean
                          else r"residual [$\mu$s]")
        row[0].legend(fontsize=8, loc="upper right")
        fig.colorbar(sc, ax=row, label="MJD", pad=0.01)
    for ax in axes[-1]:
        ax.set_xlabel("frequency assigned to the TOA [MHz]")
    what = " (epoch mean removed)" if demean else ""
    fig.suptitle(f"{psrs[0][1].name}: residuals{what} vs. frequency, true and scrambled",
                 fontsize=12, fontweight="bold")
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {outpath}")


def plot_freq_vs_mjd_scrambled(psr, outpath, seed=0):
    """Frequency against MJD, true assignment (top) and one scramble
    realization (bottom), with the frequency histogram on the right. Every
    TOA keeps the color of the band it was really observed in (LOFAR or
    high frequency), so the bottom panel shows where each band's TOAs end up.
    The permutation keeps the set of frequencies, so the two histograms have
    the same total: what changes is which TOAs fill each frequency bin."""
    freqs = np.asarray(psr.freqs)
    mjd = np.asarray(psr.toas) / 86400.
    freqs_scr = np.random.default_rng(seed).permutation(freqs)
    lofar = freqs < 300.
    groups = ((lofar, "#E69F00", "observed with LOFAR"),
              (~lofar, "#0072B2", "observed at high frequency"))
    bins = np.geomspace(freqs.min() / 1.05, freqs.max() * 1.05, 70)

    plt.rcParams.update({"font.size": 11})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharey=True, sharex="col",
                             gridspec_kw=dict(width_ratios=(5, 1.1), wspace=0.03, hspace=0.12))
    for (ax, axh), f, title in ((axes[0], freqs, "true frequencies"),
                                (axes[1], freqs_scr, "one scramble realization")):
        for sel, color, label in groups:
            ax.scatter(mjd[sel], f[sel], s=5, color=color, alpha=0.45, linewidths=0,
                       rasterized=True, label=label)
        for sel, color, _ in groups:
            axh.hist(f[sel], bins=bins, orientation="horizontal", color=color, alpha=0.25)
            axh.hist(f[sel], bins=bins, orientation="horizontal", color=color,
                     histtype="step", lw=1.4)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_ylabel("frequency [MHz]")
        ax.text(0.01, 0.97, title, transform=ax.transAxes, va="top", fontsize=12,
                fontweight="bold", bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))
        ax.grid(axis="y", which="major", color="0.85", lw=0.6)
        axh.set_xscale("log")
        axh.grid(axis="x", which="major", color="0.85", lw=0.6)
        for a in (ax, axh):
            for spine in ("top", "right"):
                a.spines[spine].set_visible(False)
    axes[0][0].set_ylim(bins[0], bins[-1])
    axes[1][0].set_xlabel("MJD")
    axes[1][1].set_xlabel("TOAs per bin")
    axes[0][0].legend(loc="upper right", fontsize=10, markerscale=3, framealpha=0.9)
    fig.suptitle(f"{psr.name}: what the frequency scramble does ({len(freqs)} TOAs)",
                 fontsize=14, fontweight="bold", y=0.95)
    fig.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {outpath}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feathers", help="glob, e.g. 'data/feathers/combined_corrected/*'")
    ap.add_argument("--pair", nargs="+", metavar="LABEL=FEATHER",
                    help="residuals vs true/scrambled frequency, one row per feather")
    ap.add_argument("--out", help="output file for --pair / --freq_mjd")
    ap.add_argument("--freq_mjd", action="store_true",
                    help="only the frequency-vs-MJD figure (true and one scramble)")
    ap.add_argument("--demean", action="store_true",
                    help="--pair: subtract each epoch's weighted mean residual")
    ap.add_argument("--psrs", nargs="+", help="only these pulsars (default: all matched)")
    ap.add_argument("--outdir", default="results/scramble/explainer")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-examples", type=int, default=16)
    args = ap.parse_args()

    import discovery as ds

    if args.pair:
        psrs = [(lab, ds.Pulsar.read_feather(path))
                for lab, path in (x.split("=", 1) for x in args.pair)]
        out = args.out or os.path.join(args.outdir, f"{psrs[0][1].name}_residuals_vs_freq_scrambled.pdf")
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        plot_residuals_vs_freq_scrambled(psrs, out, seed=args.seed, demean=args.demean)
        return
    os.makedirs(args.outdir, exist_ok=True)
    for path in sorted(glob.glob(args.feathers)):
        psr = ds.Pulsar.read_feather(path)
        if args.psrs and psr.name not in args.psrs:
            continue
        print(f"{psr.name} ({len(psr.toas)} TOAs)")
        if args.freq_mjd:
            plot_freq_vs_mjd_scrambled(psr, args.out or os.path.join(
                args.outdir, f"{psr.name}_freq_vs_mjd_scrambled.pdf"), seed=args.seed)
            continue
        plot_residuals_vs_freq(psr, os.path.join(args.outdir, f"{psr.name}_residuals_vs_freq.pdf"),
                                seed=args.seed)
        plot_scramble_demo(psr, os.path.join(args.outdir, f"{psr.name}_scramble_demo.pdf"),
                            seed=args.seed, n_examples=args.n_examples)


if __name__ == "__main__":
    main()
