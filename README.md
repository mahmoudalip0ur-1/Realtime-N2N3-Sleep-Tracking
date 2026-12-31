# Real-time detection of N2 and N3 sleep from scalp and intracranial EEG

MATLAB code for a causal sleep-stage tracker that updates every 2 s from the preceding 10 s of scalp, mesial temporal or thalamic EEG, forecasts entry into and exit from N2+N3, and drives a simulated stimulation-control rule. The repository contains the full analysis pipeline for patients with stereo-EEG and simultaneous scalp EEG, and for a public healthy-adult cohort (ANPHY-Sleep).

No patient data, patient-derived features or patient-trained models are included.

## Pipeline

Each script is self-contained (settings at the top, local functions at the bottom) and resumable. Folders come from `config_local.m`.

| Script | Cohort | What it does | Needs |
|---|---|---|---|
| `S01_Causal_Window_Features.m` | Patients | 56 causal features per channel every 2 s (10-s window) | Input data |
| `S02_Causal_Channel_Models_LOSO.m` | Patients | Running normalization, scalp and intracranial random forests (leave-one-subject-out), channel and unit posteriors | S01 |
| `S03_Fusion_Forecast_MissingModality_Latency.m` | Patients | Modality fusion, online HMM, GRU (current epoch and 1, 2, 4 epochs ahead), Markov and persistence forecasts, transition latency | S02 |
| `S04_Statistics_Exploratory_Figures.m` | Patients | Earlier statistics and exploratory figures (optional) | S03 |
| `S05_N2N3_and_FiveStage_Performance.m` | Patients | Main results: N2+N3 detection, five-stage agreement, forecasting, control rule, statistics | S02, S03 |
| `S06_Sensitivity_Window_Personalization_Latency.m` | Patients | Window-length and personalization analyses, latency budget, streaming check | Input data |
| `S07_ANPHY_Index_Reref_CausalFeatures.m` | Healthy | ANPHY-Sleep indexing, re-referencing (original, FCz), causal features, online artifact flags | ANPHY-Sleep |
| `S08_ANPHY_LOSO_Staging_Forecast_Statistics.m` | Healthy | Leave-one-participant-out staging, forecasting, control rule and statistics | S07 |
| `S09_Fast_Forest_Inference_Benchmark.m` | Patients | Flat-array forest inference, equivalence check and compute time per update | S01, S02, S06 |
| `S10_Onset_Rescoring_GateVariants_TraceExport.m` | Patients | Control-rule timing, rule variants, example-night traces for figures | S02, S03 |
| `S11_ANPHY_Final_Scalp_Classifier_Export.m` | Healthy | Final scalp tracker trained on all ANPHY-Sleep participants, exported for release | S08 |

Running the scripts in numerical order (S01 to S11) satisfies every dependency. The patient scripts (S01-S06, S09, S10) and the healthy-cohort scripts (S07, S08, S11) are independent of each other.

`functions/n2n3_tracker_apply.m` applies the released model to window features computed with the S07 feature engine.

## Requirements

MATLAB R2025b with the Signal Processing, Statistics and Machine Learning and Deep Learning toolboxes. The Parallel Computing Toolbox is optional and only changes speed. Optional compiled `lz76_mex` and `moments_mex` placed in `functions/` give the same results as the MATLAB code paths used otherwise.

## Setup

1. Copy `config_local_TEMPLATE.m` to `config_local.m` and set the three folders (`config_local.m` is ignored by git).
2. Run the scripts from the repository root.

## Input data

**Patients** (not shared). One index file and one signal file per recording in `PREP_DIR`:

- `Index/Index_Sub<ID>_<Tag>.mat` with tables
  - `Session`: `Subject`, `DateTag`, `SessionType`, `NightEpochs` (first and last epoch of the nocturnal window)
  - `Channels`: `VarName`, `Label`, `Modality` (`"Scalp"` or `"iEEG"`), `ScalpRegion`, `System` (for example `"MesialTemporal"`, `"Thalamus"`), `Structure`, `Family`, `SOZ`
  - `Epochs` (30-s): `Stage` (0 W, 1 N1, 2 N2, 3 N3, 4 REM), `Valid`, `IsArtifact`, `IsSeizure`
- `Bipolar_256Hz/Bipolar256_Sub<ID>_<Tag>.mat`: one 256-Hz vector per channel, named as `Channels.VarName` (scalp channels referenced to the contralateral mastoid, intracranial channels as adjacent-contact bipolar derivations).

**Healthy adults**. ANPHY-Sleep ([Wei et al., 2024](https://doi.org/10.1038/s41597-024-03722-1); [OSF](https://doi.org/10.17605/OSF.IO/R26FH), CC0 1.0), converted to one 256-Hz `.mat` file per channel and one hypnogram file per participant: `ANPHY_DIR/<participant>/<participant>_<CHANNEL>.mat` and `<participant>_hypnogram.mat`.

## Outputs

All outputs are written under `OUT_DIR` (healthy cohort under `OUT_DIR/ANPHY_External`): intermediate `.mat` files, `Tables/*.csv` and `Figures/`. Files in `Models_LOSO/`, `Fusion_Forecast_LOSO/`, `WindowLength_Sweep/` and the S10 example traces are derived from patient data and must stay private.

## Released model

`ANPHY_Scalp_N2N3_Tracker_FCz.mat` (attached to the GitHub release) is the tracker trained by S11 on all ANPHY-Sleep participants. It holds a `MODEL` struct with the compact random forest, the same forest as flat node arrays, the running-normalization settings, prior and transition matrices, one GRU per horizon (also as plain weight matrices), the feature-engine settings and the control rule. It contains model parameters only, derived from public ANPHY-Sleep data. See `help n2n3_tracker_apply` for inputs and outputs.

Inputs: 24 scalp electrodes (`MODEL.Electrodes`) at 256 Hz, FCz reference, with window features computed by the S07 feature engine. For a participant processed by S07:

```matlab
addpath('functions');                                           % from the repository root
load('ANPHY_Scalp_N2N3_Tracker_FCz.mat', 'MODEL');
F   = load('Features_FCz/WinFeat_<participant>.mat');          % written by S07
OUT = n2n3_tracker_apply(MODEL, F, F.Channels, F.ArtOnline);
plot(OUT.TEnd / 3600, OUT.pN2N3); hold on; stairs(OUT.TEnd / 3600, OUT.On);
xlabel('Time (h)'); ylabel('p(N2+N3)');
```

`OUT.pN2N3` is the current N2+N3 probability every 2 s, `OUT.GRU{h}` the stage probabilities `MODEL.HorizonsEpochs(h)` epochs ahead and `OUT.On` the simulated control-rule state. The first 10 min initialise the running normalization and should not be used for decisions.

## Data availability

ANPHY-Sleep is publicly available (see above). Patient recordings may be available upon reasonable request, subject to institutional policy and ethical requirements for sharing human participant data.

## Citation

If you use this code or the released model, please cite the accompanying article (citation will be added on publication) and ANPHY-Sleep (Wei et al., Scientific Data 11, 896, 2024).

## License

MIT (see `LICENSE`).
