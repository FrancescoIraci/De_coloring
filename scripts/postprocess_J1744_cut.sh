#!/bin/bash
# Post-processing of the 12 J1744-1134 SPNA runs on the datasets cut to
# MJD 56725-60096 (corrected: rnonly/dmrn; uncorrected: rnonly_sw/dmrn_sw),
# with the burn-in epochs chosen from the ll_trace.pdf inspection:
#   1. plot_posteriors.py (corner, summary.json) per run
#   2. joint corner comparisons (make_summary_compare_plots.sh cut)
#   3. GP reconstructions (run_gp_timeseries.sh) per run
#   4. red-noise time-series overlays (compare_rn_timeseries.py --raw --no_residuals)
# Run on the cluster, from anywhere (login node, e.g. under nohup):
#   nohup bash scripts/postprocess_J1744_cut.sh > logs/postprocess_J1744_cut.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."

P=J1744-1134
S=_mjd56725-60096
O=plot_output/compare/${P}_cut56725-60096_rn_timeseries

# dataset (without feathers_ and suffix), model, burn-in epochs
RUNS=(
    "lofaronly_corrected rnonly 7"
    "lofaronly_corrected dmrn 9"
    "highfreq_corrected rnonly 3"
    "highfreq_corrected dmrn 3"
    "combined_corrected rnonly 10"
    "combined_corrected dmrn 11"
    "lofaronly_uncorrected rnonly_sw 6"
    "lofaronly_uncorrected dmrn_sw 6"
    "highfreq_uncorrected rnonly_sw 5"
    "highfreq_uncorrected dmrn_sw 5"
    "combined_uncorrected rnonly_sw 10"
    "combined_uncorrected dmrn_sw 11"
)

echo "=== 1. posteriors"
for x in "${RUNS[@]}"; do
    set -- $x
    python scripts/plot_posteriors.py --samples_dir samples/feathers_$1$S --model $2 \
        --pulsar $P --burn_epochs $3
done

echo "=== 2. joint corner comparisons"
bash scripts/make_summary_compare_plots.sh cut

echo "=== 3. GP reconstructions"
for x in "${RUNS[@]}"; do
    set -- $x
    ./scripts/run_gp_timeseries.sh feathers_$1$S $2 $P --burn_epochs $3
done

echo "=== 4. red-noise time series"
rn() {
    local out=$1
    shift
    python scripts/compare_rn_timeseries.py --pulsar $P --raw --no_residuals \
        --out ${O}_$out.pdf --runs "$@"
}
# corrected model -> uncorrected model (the uncorrected runs carry the SW model)
for m in rnonly dmrn; do
    mu=${m}_sw
    for ds in lofaronly highfreq combined; do
        rn ${ds}_uncorr_vs_corr_$m feathers_${ds}_uncorrected$S:$mu feathers_${ds}_corrected$S:$m
    done
    rn corrected_3way_$m   feathers_highfreq_corrected$S:$m    feathers_combined_corrected$S:$m    feathers_lofaronly_corrected$S:$m
    rn uncorrected_3way_$m feathers_highfreq_uncorrected$S:$mu feathers_combined_uncorrected$S:$mu feathers_lofaronly_uncorrected$S:$mu
done

echo FINITO
