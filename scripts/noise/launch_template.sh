#!/bin/bash
# LAUNCHER TEMPLATE -- don't edit this file for day-to-day runs: copy it to a
# gitignored working launcher and tweak that one freely, e.g.
#   cp scripts/noise/launch_template.sh scripts/noise/launch_highfreq_dmrn.sh
#
# This script runs nothing itself, it only sbatch-es the actual job
# (run_spna.sh) for one (dataset, noise model) pair.
#
#   ALL pulsars of the dataset (array job): leave NPSRS set -> one array task
#     per feather in data/feathers/<dataset>/ (see run_spna.sh).
#   SINGLE pulsar: unset NPSRS and pass it via EXTRA_FLAGS:
#     NPSRS=""
#     EXTRA_FLAGS="--pulsar J1012+5307"
#
# The uncorrected datasets of pulsars with solar_wind: true in
# config/pulsars.json take the *_sw models (rnonly_sw, dmrn_sw).

# >>> CONFIRM: where this repo (De_coloring) lives on the cluster <<<
PROJECT_DIR=/sps/lisaf/firaci/De_coloring

# one of: {combined,highfreq,lofaronly}_{corrected,uncorrected}
DATASET=highfreq_corrected
FEATHERS_DIR=${PROJECT_DIR}/data/feathers/${DATASET}

# config/noise_models/<name>.json: rnonly, dmrn, rnonly_sw, dmrn_sw
NOISE_MODEL=dmrn

NPSRS=$(ls ${FEATHERS_DIR} | wc -l)    # one array task per feather; unset for a single run
MAX_CONCURRENT=4
EXTRA_FLAGS=""                          # forwarded to spna_sampling.py (e.g. --nepoch 5 for a smoke test)

SCRIPTS_DIR="$(dirname "$0")"
LOGDIR=${PROJECT_DIR}/logs
mkdir -p ${LOGDIR}
LOG=${LOGDIR}/spna_%A_%a.log

ARRAY_OPT=""
if [ -n "${NPSRS}" ]; then
    ARRAY_OPT="--array=0-$((NPSRS - 1))"
    if [ -n "${MAX_CONCURRENT}" ]; then
        ARRAY_OPT="${ARRAY_OPT}%${MAX_CONCURRENT}"
    fi
fi

sbatch ${ARRAY_OPT} --output=${LOG} ${SCRIPTS_DIR}/run_spna.sh ${FEATHERS_DIR} ${NOISE_MODEL} ${EXTRA_FLAGS}
