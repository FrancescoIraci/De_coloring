# De_coloring

DM(t) correction of pulsar timing data from LOFAR, and a test of whether a
Bayesian noise analysis still needs a stochastic DM term once the correction
is applied.

The DM(t) curve is measured epoch by epoch from LOFAR, smoothed with a
Matérn-3/2 GP, and subtracted from the TOAs. Noise models
(`config/noise_models/`): `rnonly` (white noise + ECORR + achromatic red
noise), `dmrn` (`rnonly` + DM GP), and `rnonly_sw` / `dmrn_sw` (+ deterministic
solar wind and SW GP, for the uncorrected data of pulsars with
`solar_wind: true`), sampled with `spna_sampling.py` (discovery + jexplore) on
the CC-IN2P3 GPU nodes.

## Layout

| path | content | git |
| --- | --- | --- |
| `data/inputs/<pulsar>/` | timing inputs: par, full tim, `epta/`, `lofar/` | yes |
| `data/derived/<pulsar>/` | pipeline working files: epoch-wise DM (`matched_correction/DMts.npy`), corrected and cut tims, refit pars, full-Tspan feathers | no |
| `data/feathers/<dataset>/<pulsar>` | feathers for the noise runs, already cut to the pulsar's analysis window | no (rsync to the cluster) |
| `config/pulsars.json` | per pulsar: input files, analysis window (`mjd_window`), `solar_wind`, pipeline settings | yes |
| `config/burnin.json` | burn-in (epochs) per pulsar / dataset / model | yes |
| `config/noise_models/` | noise-model definitions | yes |
| `config/scramble/` | scramble-test models and white-noise dictionaries | yes |
| `scripts/pipeline/` | DM correction and feather building (local, tempo2 env) | yes |
| `scripts/noise/` | noise runs, posteriors, GP reconstructions, comparisons | yes |
| `scripts/scramble/` | frequency-scrambling test for chromatic noise | yes |
| `results/dm_correction/<pulsar>/` | DM(t) and pre/post-correction residual plots | yes |
| `results/runs/<dataset>/<pulsar>/<model>/` | `summary.json`, `gp_timeseries.npz` (+ untracked corner/trace plots) | partly |
| `results/compare/<pulsar>/` | corner comparisons, red-noise and DM(t) time series | yes |
| `results/scramble/<dataset>/` | scramble lnL tables, histograms, `summary_gmat.txt` | yes |
| `notebooks/` | interactive exploration | yes |

Chains live on the cluster only, in `samples/<dataset>/<pulsar>/<model>/`.

## Datasets

Every dataset is restricted to the LOFAR time span and then to the pulsar's
`mjd_window` (`config/pulsars.json`; `null` keeps the whole LOFAR span).

| dataset | stations | DM(t) correction |
| --- | --- | --- |
| `combined_{corrected,uncorrected}` | all | yes / no |
| `highfreq_{corrected,uncorrected}` | high frequency only (GMRT included) | yes / no |
| `lofaronly_{corrected,uncorrected}` | LOFAR only | yes / no |

"Uncorrected" leaves DM1/DM2 free and NE_SW = 0.

## Workflow for a pulsar

1. **Inputs**: par and tims in `data/inputs/<pulsar>/`, an entry in
   `config/pulsars.json`.
2. **Feathers** (local, `igwn-py38-feathers` env with tempo2/libstempo):

       conda run -n igwn-py38-feathers --no-capture-output \
           python scripts/pipeline/make_feathers_matched.py --pulsars <pulsar>

   then copy them to the cluster:

       rsync -av data/feathers/ in2p3:/sps/lisaf/firaci/De_coloring/data/feathers/

3. **Noise runs** (cluster), one per dataset and model:

       sbatch scripts/noise/run_spna.sh combined_corrected dmrn --pulsar <pulsar>

   (`scripts/noise/launch_template.sh` for array jobs over all pulsars).
4. **Burn-in**: `plot_posteriors.py` per run, look at `ll_trace.pdf`, write
   the burn-in into `config/burnin.json`.
5. **Post-processing** (cluster): posteriors, comparison corners, GP
   reconstructions, red-noise time series:

       python scripts/noise/postprocess.py --pulsar <pulsar>

6. **Local**: DM(t) comparison (`scripts/noise/compare_dm_timeseries.py`,
   needs sklearn) and the scramble test (`scripts/scramble/scramb_dm_claude.py`).

Plot colors are colorblind-safe and fixed per dataset (`DATASET_STYLE` in
`scripts/noise/compare_posteriors.py`); solid lines are DM+RN, dashed RN only.

## Provenance

Timing data from the EPTA deduplicated delivery. The earlier history of this
project (full-Tspan analyses, the other nine DR2low pulsars processed with
an older version of the pipeline, the LaTeX summary of the first three
pulsars) is in the git history and in the archived repository
`De_coloring_archive`.
