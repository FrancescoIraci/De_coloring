#!/bin/bash
# Regenerates every corner-plot comparison referenced in summary/sections/*.tex
# (each as one joint corner: RN and DM parameters together, rnonly runs only in
# the RN panels), plus one 3-station-set + rnonly corner per pulsar
# (<pulsar>_joint.pdf), each run with its own burn-in
# (DATASET:MODEL:BURN_EPOCHS, values chosen from the ll_trace.pdf inspections).
# The same set is made for the cut datasets: J1012+5307 to MJD 57000-59300,
# J1744-1134 to MJD 56725-60096 (outputs named <pulsar>_cut<LO>-<HI>_*). The
# J1744 cut uncorrected runs carry the solar-wind model (dmrn_sw/rnonly_sw).
# Needs samples/, so run it on the cluster, from anywhere:
#   bash scripts/make_summary_compare_plots.sh          # full and cut datasets
#   bash scripts/make_summary_compare_plots.sh full     # full datasets only
#   bash scripts/make_summary_compare_plots.sh cut      # cut datasets only
set -euo pipefail
WHICH=${1:-all}
cd "$(dirname "$0")/.."

C=feathers_combined_corrected
U=feathers_combined_uncorrected
HF=feathers_highfreq_corrected
HFU=feathers_highfreq_uncorrected
LO=feathers_lofaronly_corrected
LOU=feathers_lofaronly_uncorrected

cmp() {
    local psr=$1 name=$2
    shift 2
    python scripts/compare_posteriors.py --pulsar "$psr" --joint \
        --out "plot_output/compare/${name}.pdf" --runs "$@"
}

# args: pulsar, output-name tag, dataset suffix, then burn-in epochs per run:
# highfreq corrected dmrn/rnonly, lofaronly corrected dmrn/rnonly, combined
# corrected dmrn/rnonly, combined uncorrected dmrn/rnonly, lofaronly
# uncorrected dmrn/rnonly, highfreq uncorrected rnonly.
# The uncorrected datasets use the models in $DMU/$RNU (set per call).
DMU=dmrn; RNU=rnonly
common() {
    local p=$1 t=$2 s=$3 hfd=$4 hfr=$5 lod=$6 lor=$7 cd=$8 cr=$9 ud=${10} ur=${11} loud=${12} lour=${13} hfu=${14}
    local c=$C$s u=$U$s hf=$HF$s hfun=$HFU$s lo=$LO$s lou=$LOU$s
    cmp "$p" "$p$t"                                        $hf:rnonly:$hfr $hf:dmrn:$hfd
    cmp "$p" "$p${t}_lofaronly_corrected_rnonly_vs_dmrn"   $lo:rnonly:$lor $lo:dmrn:$lod
    cmp "$p" "$p${t}_corrected_dmrn_3way"                  $hf:dmrn:$hfd $lo:dmrn:$lod $c:dmrn:$cd
    cmp "$p" "$p${t}_corrected_rnonly_3way"                $hf:rnonly:$hfr $lo:rnonly:$lor $c:rnonly:$cr
    cmp "$p" "$p${t}_uncorrected_vs_corrected"             $u:$DMU:$ud $c:dmrn:$cd
    cmp "$p" "$p${t}_lofaronly_corr_vs_uncorr_dmrn"        $lo:dmrn:$lod $lou:$DMU:$loud
    cmp "$p" "$p${t}_lofaronly_corr_vs_uncorr_rnonly"      $lo:rnonly:$lor $lou:$RNU:$lour
    cmp "$p" "$p${t}_rnonly-corrected_vs_dmrn-uncorrected" $c:rnonly:$cr $u:$DMU:$ud
    cmp "$p" "$p${t}_lofaronly_uncorrected_rnonly_vs_dmrn" $lou:$RNU:$lour $lou:$DMU:$loud
    cmp "$p" "$p${t}_highfreq_corr_vs_uncorr_rnonly"       $hf:rnonly:$hfr $hfun:$RNU:$hfu
    cmp "$p" "$p${t}_rnonly_highfreqU_vs_lofaronlyU_vs_combinedU" \
        $hfun:$RNU:$hfu $lou:$RNU:$lour $u:$RNU:$ur
    cmp "$p" "$p${t}_joint"                                $c:dmrn:$cd $hf:dmrn:$hfd $lo:dmrn:$lod $c:rnonly:$cr
}

if [ "$WHICH" = all ] || [ "$WHICH" = full ]; then
    #       pulsar     tag sfx hfd hfr lod lor cd cr ud ur loud lour hfu
    common  J1012+5307 ""  ""  4   4   7   4   12 19 8  8  4    4    4
    common  J1640+2224 ""  ""  4   4   4   4   4  4  4  4  4    4    4
    common  J1744-1134 ""  ""  4   4   6   6   16 16 12 12 6    6    4
    cmp J1012+5307 J1012+5307_rnonly_combined_vs_highfreq $C:rnonly:19 $HF:rnonly:4
fi

if [ "$WHICH" = all ] || [ "$WHICH" = cut ]; then
    #       pulsar     tag               sfx               hfd hfr lod lor cd cr ud ur loud lour hfu
    common  J1012+5307 _cut57000-59300   _mjd57000-59300   6   4   4   4   10 8  10 10 5    6    3
    # highfreq uncorrected also has a dmrn run here (not in the full datasets)
    S=_mjd57000-59300; O=J1012+5307_cut57000-59300
    cmp J1012+5307 ${O}_highfreq_corr_vs_uncorr_dmrn                $HF$S:dmrn:6   $HFU$S:dmrn:3
    cmp J1012+5307 ${O}_highfreq_rnonly-corrected_vs_dmrn-uncorrected $HF$S:rnonly:4 $HFU$S:dmrn:3
    cmp J1012+5307 ${O}_highfreq_uncorrected_rnonly_vs_dmrn         $HFU$S:rnonly:3 $HFU$S:dmrn:3

    DMU=dmrn_sw; RNU=rnonly_sw
    common  J1744-1134 _cut56725-60096   _mjd56725-60096   3   3   9   7   11 10 11 10 6    6    5
    S=_mjd56725-60096; O=J1744-1134_cut56725-60096
    cmp J1744-1134 ${O}_highfreq_corr_vs_uncorr_dmrn                $HF$S:dmrn:3   $HFU$S:dmrn_sw:5
    cmp J1744-1134 ${O}_highfreq_rnonly-corrected_vs_dmrn-uncorrected $HF$S:rnonly:3 $HFU$S:dmrn_sw:5
    cmp J1744-1134 ${O}_highfreq_uncorrected_rnonly_vs_dmrn         $HFU$S:rnonly_sw:5 $HFU$S:dmrn_sw:5
    DMU=dmrn; RNU=rnonly
fi
