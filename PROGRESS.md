# NeuroMFA BCI Progress Report

Date: 2026-05-20

## Current Status

Implementation has moved from planning into a runnable first pipeline. The repository now contains a Python package, BNCI2014_001 data loading, preprocessing, classical sanity baseline, neural training/checkpointing, weight-based NeuroMFA, activation-based NeuroMFA, and tests.

The main result so far is that the data path is real: BNCI2014_001 subject 1 was downloaded, windowed, split into train/validation/test, and used for both CSP+LDA and neural pilots.

## Implemented Components

- Project package and editable install metadata: `pyproject.toml`
- Dataset configs:
  - `configs/dataset/bnci2014_001.yaml`
  - `configs/dataset/physionet_mi.yaml`
- Experiment configs:
  - `configs/experiment/cross_session.yaml`
  - `configs/experiment/loso.yaml`
  - `configs/experiment/calibration.yaml`
- Model configs:
  - `configs/model/eegnet.yaml`
  - `configs/model/shallowconvnet.yaml`
  - `configs/model/deep4net.yaml`
- BNCI cross-session loader:
  - `src/neuromfabci/data/bnci.py`
- MOABB/Braindecode loader wrapper:
  - `src/neuromfabci/data/load_moabb.py`
- Split helpers:
  - `src/neuromfabci/data/splits.py`
- Model builder:
  - `src/neuromfabci/models/build_model.py`
- Weight-based neuron-interaction graph:
  - `src/neuromfabci/graphs/weight_graph.py`
- Activation-based neuron-interaction graph:
  - `src/neuromfabci/graphs/activation_graph.py`
- NeuroMFA metric computation:
  - `src/neuromfabci/neuromfa/metrics.py`
- Neural training/checkpoint loop:
  - `src/neuromfabci/train/train.py`
- Neural evaluation:
  - `src/neuromfabci/train/evaluate.py`
- CSP+LDA sanity baseline:
  - `src/neuromfabci/train/classical.py`
  - `src/neuromfabci/train/run_bnci_csp_baseline.py`
- BNCI neural pilot runner:
  - `src/neuromfabci/train/run_bnci_pilot.py`
- Strict JSON output sanitation:
  - `src/neuromfabci/utils.py`
- Tests:
  - `tests/test_activation_graph.py`
  - `tests/test_checkpointing.py`
  - `tests/test_classical.py`
  - `tests/test_neuromfa_metrics.py`
  - `tests/test_splits.py`
  - `tests/test_utils.py`
  - `tests/test_weight_graph.py`

## Verified Runs

### Test Suite

Command:

```powershell
python -m pytest
```

Result:

- 9 tests passed.

### CSP+LDA Baseline

Command:

```powershell
python -m neuromfabci.train.run_bnci_csp_baseline --subject 1 --batch-size 128 --output-dir results/bnci_csp_baseline_s1
```

Output artifact:

- `results/bnci_csp_baseline_s1/subject_01_summary.json`

Data split:

- Subject: 1
- Train session: `0train`
- Test session: `1test`
- Train windows: 230
- Validation windows: 58
- Test windows: 288
- Sampling rate after preprocessing: 100 Hz
- Window size: 400 samples
- Bandpass: 4-40 Hz

Metrics:

- Validation balanced accuracy: 0.6545
- Validation macro F1: 0.6520
- Test balanced accuracy: 0.6319
- Test macro F1: 0.6108
- Test Cohen kappa: 0.5093

Interpretation:

The CSP+LDA result is well above four-class chance level of 0.25. This strongly suggests that labels, train/test sessions, preprocessing, and basic evaluation are working.

### Tiny Neural Pilot with Weight and Activation NeuroMFA

Command:

```powershell
python -m neuromfabci.train.run_bnci_pilot --subject 1 --model tiny --epochs 1 --batch-size 128 --activation-neuromfa --output-dir results/bnci_pilot_tiny_activation_s1
```

Output artifacts:

- `results/bnci_pilot_tiny_activation_s1/pilot_summary.json`
- `results/bnci_pilot_tiny_activation_s1/metrics.jsonl`
- `results/bnci_pilot_tiny_activation_s1/checkpoints/epoch_001.pt`

Metrics:

- Validation balanced accuracy: 0.1819
- Test balanced accuracy: 0.2813
- Weight NIN nodes: 29
- Weight NIN edges: 88
- Weight NeuroMFA spectrum width: 2.7813
- Weight NeuroMFA alpha peak: 2.8462
- Activation NIN nodes: 28
- Activation NIN edges: 192
- Activation NeuroMFA spectrum width: 3.4037
- Activation NeuroMFA alpha peak: 3.3006

Interpretation:

This confirms that checkpointing, weight-NIN extraction, activation-NIN extraction, and NeuroMFA metric computation work on real BNCI windows. The tiny model is not part of the formal experiment plan; it is only a fast smoke-test model.

### Deep4Net One-Epoch Pilot with Weight NeuroMFA

Command:

```powershell
python -m neuromfabci.train.run_bnci_pilot --subject 1 --model deep4net --epochs 1 --batch-size 64 --output-dir results/bnci_pilot_deep4_s1
```

Output artifacts:

- `results/bnci_pilot_deep4_s1/pilot_summary.json`
- `results/bnci_pilot_deep4_s1/metrics.jsonl`
- `results/bnci_pilot_deep4_s1/checkpoints/epoch_001.pt`

Metrics:

- Validation balanced accuracy: 0.2665
- Test balanced accuracy: 0.2465
- Weight NIN nodes: 405
- Weight NIN edges: 27,700
- Weight NeuroMFA spectrum width: 2.0745
- Weight NeuroMFA alpha peak: 2.4288
- Mean log-log fit quality: 0.8650

Interpretation:

This confirms that the first concrete milestone is technically reachable: a Deep4Net checkpoint can be trained on BNCI subject 1, converted into a filter-level weight NIN, and passed through NeuroMFA. However, one epoch is not enough to judge decoder quality.

### EEGNet Subject-1 Sanity Run

Command:

```powershell
python -m neuromfabci.train.run_bnci_pilot --subject 1 --model eegnet --epochs 20 --batch-size 64 --activation-neuromfa --output-dir results/bnci_pilot_eegnet_s1_e20
```

Output artifacts:

- `results/bnci_pilot_eegnet_s1_e20/pilot_summary.json`
- `results/bnci_pilot_eegnet_s1_e20/metrics.jsonl`
- `results/bnci_pilot_eegnet_s1_e20/checkpoints/epoch_001.pt` through `epoch_020.pt`

Metrics:

- Final epoch: 20
- Validation balanced accuracy: 0.3420
- Test balanced accuracy: 0.3229
- Test macro F1: 0.2331
- Test Cohen kappa: 0.0972
- Weight NIN nodes: 61
- Weight NIN edges: 360
- Weight NeuroMFA spectrum width: 4.9204
- Weight NeuroMFA alpha peak: 4.0622
- Activation NIN nodes: 60
- Activation NIN edges: 704
- Activation NeuroMFA spectrum width: 7.5218
- Activation NeuroMFA alpha peak: 2.3806

Interpretation:

EEGNet trained and evaluated without crashing, saved checkpoints, produced confusion matrices, and generated both weight-based and activation-based NeuroMFA metrics. Performance is weak but above four-class chance on the test session. The confusion matrix is plausible but imbalanced: the model overpredicts class 2 after 20 epochs, so the neural baseline should not be interpreted as tuned.

## Does This Conclude Experiment 0?

Yes. Experiment 0 is now closed.

The implementation has satisfied the Experiment 0 requirements:

- BNCI2014_001 loads successfully.
- Subject 1 cross-session split works.
- Preprocessing and windowing work.
- CSP+LDA produces plausible, above-chance performance.
- EEGNet trains without crashing.
- Checkpoints are saved.
- Confusion matrices are generated.
- Weight-based and activation-based NeuroMFA metrics can be computed.
- CSP+LDA is well above chance.
- EEGNet is above chance on the held-out test session.

Important caveat:

Experiment 0 is a pipeline sanity check, not a tuned modeling result. EEGNet is only modestly above chance and overpredicts one class. This is acceptable for closing Experiment 0 because the purpose was to validate data loading, preprocessing, training, evaluation, and checkpoint/NeuroMFA mechanics.

## Experiment 1 Entry Criteria

Experiment 1 should now proceed exactly as the plan states:

- For each subject in BNCI2014_001, train on session `0train`.
- Validate on a held-out portion of session `0train`.
- Test on session `1test`.
- Include EEGNet, ShallowConvNet, and Deep4Net.
- Use multiple seeds.
- Save checkpoints.
- Compute NeuroMFA metrics over checkpoints.
- Aggregate final test balanced accuracy, generalization gap, kappa, macro F1, and structural metrics.

The first Experiment 1 tranche should be a controlled run that exercises the grid machinery before scaling to the full 9 subjects x 3 models x 5 seeds design.

## Experiment 1 Progress

Status: complete for the planned within-subject cross-session grid.

Experiment 1 requires the within-subject cross-session design across all BNCI2014_001 subjects, three model families, and multiple seeds. The full planned grid is:

- 9 subjects
- 3 models: EEGNet, ShallowConvNet, Deep4Net
- 5 seeds
- Total: 135 training runs

Because that grid is large, the first completed tranche was intentionally limited to:

- Subject: 1
- Models: EEGNet, ShallowConvNet, Deep4Net
- Seed: 1
- Epochs: 20
- Split: train on `0train`, validate on held-out `0train`, test on `1test`
- Output root: `results/experiment1_cross_session_tranche1_seedfixed`

Important reproducibility note:

An earlier tranche was written to `results/experiment1_cross_session_tranche1`, but it was superseded because the model initialization seed was being set after model construction. The runner has been fixed so the seed is applied before model construction. Treat `results/experiment1_cross_session_tranche1_seedfixed` as the valid Experiment 1 tranche.

### Experiment 1 Tranche 1 Results

Command:

```powershell
python -m neuromfabci.train.run_experiment1_cross_session --subjects 1 --models eegnet shallowconvnet deep4net --seeds 1 --epochs 20 --batch-size 64 --output-dir results/experiment1_cross_session_tranche1_seedfixed --skip-existing
```

Summary artifact:

- `results/experiment1_cross_session_tranche1_seedfixed/summary.jsonl`

Per-run artifacts:

- `results/experiment1_cross_session_tranche1_seedfixed/subject_01/eegnet/seed_01/summary.json`
- `results/experiment1_cross_session_tranche1_seedfixed/subject_01/shallowconvnet/seed_01/summary.json`
- `results/experiment1_cross_session_tranche1_seedfixed/subject_01/deep4net/seed_01/summary.json`

Results:

| Subject | Model | Seed | Epochs | Validation balanced accuracy | Test balanced accuracy | Generalization gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | EEGNet | 1 | 20 | 0.4033 | 0.4549 | -0.0516 |
| 1 | ShallowConvNet | 1 | 20 | 0.5723 | 0.6528 | -0.0805 |
| 1 | Deep4Net | 1 | 20 | 0.3214 | 0.3785 | -0.0570 |

Interpretation:

All three planned model families now run through the Experiment 1 cross-session harness and produce checkpointed weight-NeuroMFA metrics. ShallowConvNet is currently strongest on subject 1, which is plausible for motor-imagery EEG. EEGNet and Deep4Net are above chance but weaker in this first seed/20-epoch tranche.

### Experiment 1 Full Grid Results

Command:

```powershell
python -m neuromfabci.train.run_experiment1_cross_session --subjects 1 2 3 4 5 6 7 8 9 --models eegnet shallowconvnet deep4net --seeds 1 2 3 4 5 --epochs 100 --batch-size 64 --output-dir results/experiment1_cross_session_full_e100 --skip-existing
```

Completion check:

- Expected runs: 135
- Completed runs in `summary.jsonl`: 135
- Subjects present: 1-9
- Models present: EEGNet, ShallowConvNet, Deep4Net
- Seeds present: 1-5
- Missing subject/model/seed combinations: 0

Primary output:

- `results/experiment1_cross_session_full_e100/summary.jsonl`

Aggregate tables:

- `results/experiment1_cross_session_full_e100/tables/experiment1_per_run.csv`
- `results/experiment1_cross_session_full_e100/tables/experiment1_by_model.csv`
- `results/experiment1_cross_session_full_e100/tables/experiment1_by_subject_model.csv`

Model-level summary:

| Model | Runs | Mean test balanced accuracy | Std test balanced accuracy | Mean validation balanced accuracy | Mean generalization gap | Mean test macro F1 | Mean weight spectrum width | Mean weight alpha peak | Mean weight R2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ShallowConvNet | 45 | 0.6103 | 0.1401 | 0.6285 | 0.0182 | 0.6025 | 5.0668 | 5.1140 | 0.8562 |
| EEGNet | 45 | 0.4772 | 0.1344 | 0.4559 | -0.0212 | 0.4333 | 4.4264 | 3.5973 | 0.9093 |
| Deep4Net | 45 | 0.4076 | 0.1388 | 0.4008 | -0.0067 | 0.3986 | 2.2368 | 2.5438 | 0.8683 |

Interpretation:

Experiment 1 is complete as a data-generation step. ShallowConvNet is the strongest within-subject cross-session model on average. EEGNet is second. Deep4Net is weakest under the current preprocessing and training protocol. This ranking is plausible for motor-imagery EEG, where ShallowConvNet's frequency/spatial-filter bias is well matched to the task.

The NeuroMFA outputs are also complete for the final checkpoint of each run. At model level, ShallowConvNet has the largest mean weight-spectrum width and highest mean alpha peak, while Deep4Net has the smallest mean spectrum width. Whether those structural metrics predict generalization beyond validation accuracy is not yet established; that belongs to the next analysis step.

Next analysis step:

- Correlate checkpoint/final NeuroMFA metrics with final test balanced accuracy.
- Compute partial correlations controlling for validation balanced accuracy, model family, subject, and seed.
- Compare whether NeuroMFA adds predictive value beyond validation accuracy.
- Build the model-selection analysis described in Section 14 of `implementationplan.md`.

## Experiment 1 Statistical Analysis

Status: initial Section 14 analysis complete for weight-based NeuroMFA.

Command:

```powershell
python -m neuromfabci.analysis.experiment1_statistics results/experiment1_cross_session_full_e100 --output-dir results/experiment1_cross_session_full_e100/statistics
```

Analysis artifacts:

- `results/experiment1_cross_session_full_e100/statistics/experiment1_checkpoint_metrics.csv`
- `results/experiment1_cross_session_full_e100/statistics/experiment1_neuromfa_correlations.csv`
- `results/experiment1_cross_session_full_e100/statistics/experiment1_partial_regressions.csv`
- `results/experiment1_cross_session_full_e100/statistics/experiment1_seed_selection_epoch20.csv`
- `results/experiment1_cross_session_full_e100/statistics/experiment1_seed_selection_epoch20_summary.csv`
- `results/experiment1_cross_session_full_e100/statistics/experiment1_statistics_summary.json`

Analysis coverage:

- Final runs: 135
- Epoch-level rows: 13,500
- Rows with checkpointed NeuroMFA metrics: 4,860
- Checked epochs for correlation summaries: 1, 5, 10, 20, 50, 100

### Correlation Results

The strongest overall weight-NeuroMFA correlation with final test balanced accuracy was:

- Epoch: 100
- Metric: `alpha_peak`
- Spearman r: 0.4559
- p-value: 2.75e-08
- n: 135

Very similar overall correlation was observed for final `spectrum_width`:

- Epoch: 100
- Metric: `spectrum_width`
- Spearman r: 0.4554
- p-value: 2.87e-08
- n: 135

However, validation accuracy is much more predictive:

- Epoch 100 validation balanced accuracy vs test balanced accuracy:
  - Spearman r: 0.9093
  - p-value: 1.74e-52

Interpretation:

Weight-NeuroMFA metrics do correlate with held-out performance in the pooled full-grid data, but that pooled relationship is weaker than validation accuracy and may be partly driven by between-model structural differences.

### Model-Specific Correlations

At epoch 100:

| Scope | Metric | Spearman r | p-value |
| --- | --- | ---: | ---: |
| Deep4Net | `alpha_peak` | 0.4905 | 6.25e-04 |
| Deep4Net | `mean_r2` | 0.3745 | 1.13e-02 |
| Deep4Net | `spectrum_width` | 0.3339 | 2.50e-02 |
| EEGNet | `alpha_peak` | -0.2298 | 1.29e-01 |
| EEGNet | `spectrum_width` | -0.2227 | 1.41e-01 |
| ShallowConvNet | `mean_r2` | -0.4284 | 3.32e-03 |
| ShallowConvNet | `alpha_peak` | -0.2753 | 6.72e-02 |

Interpretation:

The within-model picture is mixed. Deep4Net shows the clearest positive within-model relationship between final NeuroMFA structure and test performance. EEGNet does not show a clear within-model signal. ShallowConvNet shows a negative relationship for mean log-log fit quality. This argues against making a broad claim that one NeuroMFA metric universally predicts BCI decoder generalization across architectures.

### Partial Regression Results

Fixed-effect partial regressions controlled for:

- Validation balanced accuracy
- Model family
- Subject
- Seed

Outcome:

- Test balanced accuracy

Results for standardized final NeuroMFA metrics:

| Metric | n | Coefficient | p-value | Model R2 |
| --- | ---: | ---: | ---: | ---: |
| `spectrum_width` | 135 | -0.0450 | 0.120 | 0.9236 |
| `alpha_peak` | 135 | -0.0319 | 0.132 | 0.9235 |
| `mean_r2` | 135 | 0.0037 | 0.818 | 0.9219 |
| `asymmetry` | 51 | 0.0331 | 0.798 | 0.9726 |

Interpretation:

The final weight-NeuroMFA metrics do not currently explain significant additional variance after controlling for validation accuracy, model family, subject, and seed. This is an important negative/limiting result. The current evidence supports "NeuroMFA metrics are structurally informative and correlate with performance in pooled data," but it does not yet support "final weight-NeuroMFA independently predicts generalization beyond validation accuracy."

### Model-Selection Analysis

At epoch 20, seed-selection strategies were compared across 27 subject/model groups.

| Strategy | Groups | Mean selected test balanced accuracy |
| --- | ---: | ---: |
| Lowest validation loss | 27 | 0.5076 |
| Validation accuracy only | 27 | 0.5045 |
| Validation + spectrum width | 27 | 0.5044 |
| Spectrum width only | 27 | 0.5010 |
| Validation + alpha peak | 27 | 0.4985 |
| Alpha peak only | 27 | 0.4902 |

Reference values:

- Mean seed test balanced accuracy: 0.4983
- Mean oracle-best seed test balanced accuracy: 0.5449

Interpretation:

The initial model-selection result does not show an advantage for adding final weight-NeuroMFA metrics to validation accuracy. Validation loss and validation accuracy remain slightly better seed-selection criteria in this analysis. This does not rule out more useful NeuroMFA dynamics, but it means the simple epoch-20 final-metric strategy is not enough.

### Current Section 14 Conclusion

The analysis is useful but not yet a strong positive result.

What is supported:

- The full Experiment 1 pipeline is now analyzable.
- Weight-NeuroMFA metrics show nontrivial relationships with held-out performance.
- Structural metrics differ meaningfully across architectures.
- Deep4Net has a promising within-model positive NeuroMFA/performance signal.

What is not yet supported:

- Final weight-NeuroMFA does not independently predict held-out performance after fixed-effect controls.
- Simple NeuroMFA-assisted seed selection does not outperform validation-based selection.
- We cannot yet claim a practical model-selection or early-stopping improvement.

Recommended next step:

Move from final checkpoint metrics to training-dynamics features:

- Initial value
- Final value
- Change from epoch 1 to epoch 20
- Change from epoch 1 to epoch 100
- Early slope over epochs 1-20
- Area under the metric curve
- Stabilization behavior

This is closer to the original hypothesis that the trajectory of structural organization during training may be more predictive than a single final NeuroMFA spectrum.

## Experiment 1 Dynamics Analysis

Status: complete for first-pass weight-NeuroMFA training dynamics.

Command:

```powershell
python -m neuromfabci.analysis.experiment1_dynamics results/experiment1_cross_session_full_e100 --output-dir results/experiment1_cross_session_full_e100/dynamics
```

Analysis artifacts:

- `results/experiment1_cross_session_full_e100/dynamics/experiment1_dynamics_features.csv`
- `results/experiment1_cross_session_full_e100/dynamics/experiment1_dynamics_correlations.csv`
- `results/experiment1_cross_session_full_e100/dynamics/experiment1_dynamics_partial_regressions.csv`
- `results/experiment1_cross_session_full_e100/dynamics/experiment1_dynamics_seed_selection.csv`
- `results/experiment1_cross_session_full_e100/dynamics/experiment1_dynamics_seed_selection_summary.csv`
- `results/experiment1_cross_session_full_e100/dynamics/experiment1_dynamics_summary.json`

Analysis coverage:

- Runs: 135
- Dynamic features: 27
- Metrics analyzed: `spectrum_width`, `alpha_peak`, `mean_r2`
- Dynamic summaries: initial, final, early change, full change, relative full change, early slope, late slope, area under curve, late stability

### Dynamics Correlation Results

The strongest single correlation was model-specific:

- Scope: Deep4Net
- Feature: `alpha_peak_late_slope_50_100`
- Spearman r: 0.6736
- p-value: 3.95e-07
- n: 45

The strongest pooled dynamics/final-feature correlations remained the final or whole-training `alpha_peak` and `spectrum_width` summaries:

| Scope | Feature | Spearman r | p-value |
| --- | --- | ---: | ---: |
| Overall | `alpha_peak_final` | 0.4559 | 2.75e-08 |
| Overall | `spectrum_width_final` | 0.4554 | 2.87e-08 |
| Overall | `alpha_peak_initial` | 0.4459 | 5.96e-08 |
| Overall | `alpha_peak_auc_1_100` | 0.4329 | 1.57e-07 |

Interpretation:

The dynamics table confirms that Deep4Net has the clearest architecture-specific NeuroMFA/performance relationship. In pooled data, final or integrated structural level is still more visible than most slope features, which means the current evidence should not be oversold as a universal training-trajectory law.

### Dynamics Partial Regression Results

Fixed-effect partial regressions again controlled for:

- Validation balanced accuracy
- Model family
- Subject
- Seed

Outcome:

- Test balanced accuracy

Top results:

| Feature | n | Coefficient | p-value | Model R2 |
| --- | ---: | ---: | ---: | ---: |
| `mean_r2_early_slope_1_20` | 135 | 0.0114 | 0.00994 | 0.9251 |
| `mean_r2_change_1_20` | 135 | 0.0097 | 0.0404 | 0.9245 |
| `alpha_peak_initial` | 135 | -0.1813 | 0.0418 | 0.9250 |
| `spectrum_width_late_slope_50_100` | 135 | -0.0104 | 0.0937 | 0.9239 |

Interpretation:

This is the first positive fixed-effect result for Section 14. Early improvement in NeuroMFA log-log fit quality, represented by `mean_r2_early_slope_1_20` and `mean_r2_change_1_20`, adds a small but statistically detectable signal after controlling for validation accuracy, model, subject, and seed. The effect size is modest, so the practical claim should be conservative: training-dynamics features may add signal, but they are not yet a replacement for validation metrics.

### Dynamics Seed-Selection Analysis

Seed-selection strategies were compared across the 27 subject/model groups using epoch-20 validation metrics and early NeuroMFA dynamics.

| Strategy | Groups | Mean selected test balanced accuracy |
| --- | ---: | ---: |
| Validation epoch 20 + `spectrum_width_change_1_20` | 27 | 0.5123 |
| `alpha_peak_change_1_20` only | 27 | 0.5111 |
| `spectrum_width_change_1_20` only | 27 | 0.5103 |
| Validation epoch 20 + `mean_r2_early_slope_1_20` | 27 | 0.5095 |
| Validation epoch 20 + `spectrum_width_early_slope_1_20` | 27 | 0.5085 |
| Lowest validation loss at epoch 20 | 27 | 0.5076 |
| Validation accuracy at epoch 20 only | 27 | 0.5045 |

Reference values:

- Mean seed test balanced accuracy: 0.4983
- Mean oracle-best seed test balanced accuracy: 0.5449

Interpretation:

The dynamics-based selection pass is mildly positive. The best simple rule, epoch-20 validation accuracy plus early spectrum-width change, beats epoch-20 validation accuracy alone by about 0.0078 balanced-accuracy points and beats lowest epoch-20 validation loss by about 0.0048. This is not a large margin, but it is directionally consistent with the plan's hypothesis that structural training dynamics may help identify better seeds earlier than final validation metrics alone.

### Updated Section 14 Conclusion

Experiment 1 is now complete as both a data-generation step and a first-pass Section 14 analysis.

What is supported:

- The full within-subject BNCI2014_001 grid completed with no missing subject/model/seed combinations.
- Pooled final NeuroMFA metrics correlate with held-out test performance.
- Final NeuroMFA metrics alone do not add clear independent value after controls.
- Early NeuroMFA dynamics, especially `mean_r2` improvement over epochs 1-20, do add a small independent signal in fixed-effect regression.
- Simple early seed-selection rules using NeuroMFA dynamics slightly outperform epoch-20 validation-only selection.

What remains bounded:

- Validation accuracy is still the dominant predictor.
- The best dynamics improvements are modest.
- Deep4Net shows the clearest architecture-specific structural signal; EEGNet and ShallowConvNet are more mixed.
- The current analysis is weight-NeuroMFA only. Activation-NeuroMFA was proven in Experiment 0, but not yet scaled across the full Experiment 1 grid.

Recommended next step:

Proceed to the next planned experiment only after preserving this result set. If the next experiment expands the hypothesis, the highest-value direction is to test whether activation-based NeuroMFA or calibration/low-data transfer makes the dynamics signal stronger than it is in the within-subject cross-session setting.

## Experiment 1 Activation-NeuroMFA Comparison

Status: complete for final-checkpoint activation-vs-weight NeuroMFA on the full Experiment 1 grid.

Command:

```powershell
python -m neuromfabci.analysis.experiment1_activation_comparison results/experiment1_cross_session_full_e100 --output-dir results/experiment1_cross_session_full_e100/activation_comparison --activation-max-batches 4 --skip-existing
```

Implementation note:

ShallowConvNet and Deep4Net use Braindecode's fused `CombinedConv` module. The activation graph extractor now treats this called parent module as a supported activation layer. Without that fix, ShallowConvNet produced no intermediate activation nodes because the child temporal/spatial Conv2d modules are present in the module tree but are not directly called during forward execution.

Analysis artifacts:

- `results/experiment1_cross_session_full_e100/activation_comparison/experiment1_activation_weight_comparison.csv`
- `results/experiment1_cross_session_full_e100/activation_comparison/experiment1_activation_weight_comparison.jsonl`
- `results/experiment1_cross_session_full_e100/activation_comparison/experiment1_activation_correlations.csv`
- `results/experiment1_cross_session_full_e100/activation_comparison/experiment1_activation_partial_regressions.csv`
- `results/experiment1_cross_session_full_e100/activation_comparison/experiment1_activation_paired_metric_summary.csv`
- `results/experiment1_cross_session_full_e100/activation_comparison/experiment1_activation_comparison_summary.json`

Coverage:

- Runs analyzed: 135
- EEGNet: 45
- ShallowConvNet: 45
- Deep4Net: 45
- Activation batches per run: 4 validation batches
- Checkpoint analyzed: final epoch 100

### Paired Activation vs Weight Metrics

| Metric | n | Weight mean | Activation mean | Activation - weight |
| --- | ---: | ---: | ---: | ---: |
| `spectrum_width` | 135 | 3.9100 | 5.4804 | 1.5704 |
| `alpha_peak` | 135 | 3.7517 | 2.9885 | -0.7632 |
| `mean_r2` | 135 | 0.8779 | 0.8847 | 0.0068 |
| `asymmetry` | 48 | 0.9327 | 0.0158 | -0.9169 |

Interpretation:

Activation graphs are not just a duplicate of weight graphs. They have substantially wider spectra on average, lower alpha peaks, and slightly higher log-log fit quality. This supports keeping activation-NeuroMFA as a separate graph definition rather than treating it as a cosmetic variant.

### Activation Correlation Results

The strongest activation-only correlation with final test balanced accuracy was:

- Scope: Deep4Net
- Feature: `activation_asymmetry`
- Spearman r: 0.3926
- p-value: 0.00764
- n: 45

Other activation-only results were weaker:

| Scope | Feature | Spearman r | p-value |
| --- | --- | ---: | ---: |
| EEGNet | `activation_mean_r2` | 0.2311 | 0.127 |
| Overall | `activation_asymmetry` | 0.2238 | 0.0252 |
| Overall | `activation_spectrum_width` | 0.1618 | 0.0608 |
| Overall | `activation_alpha_peak` | -0.1625 | 0.0596 |
| Overall | `activation_mean_r2` | -0.0647 | 0.456 |

For comparison, the strongest correlation in the combined activation/weight table remained weight-based:

- Scope: Deep4Net
- Feature: `weight_alpha_peak`
- Spearman r: 0.4905
- p-value: 0.000625
- n: 45

### Activation Partial Regression Results

Fixed-effect partial regressions controlled for:

- Validation balanced accuracy
- Model family
- Subject
- Seed

Outcome:

- Test balanced accuracy

Top rows:

| Feature | n | Coefficient | p-value | Model R2 |
| --- | ---: | ---: | ---: | ---: |
| `weight_spectrum_width` | 135 | -0.0450 | 0.120 | 0.9236 |
| `activation_minus_weight_spectrum_width` | 135 | 0.0152 | 0.121 | 0.9238 |
| `activation_mean_r2` | 135 | -0.0087 | 0.121 | 0.9236 |
| `activation_spectrum_width` | 135 | 0.0170 | 0.243 | 0.9230 |
| `activation_alpha_peak` | 135 | 0.0041 | 0.494 | 0.9222 |

Interpretation:

Final-checkpoint activation-NeuroMFA does not currently improve the primary predictive result. It is structurally distinct from weight-NeuroMFA, and Deep4Net activation asymmetry has a model-specific relationship with test accuracy, but activation metrics do not add a clear independent signal after validation accuracy, model, subject, and seed controls. The stronger positive result remains the early weight-NeuroMFA dynamics signal from Experiment 1.

### Updated Next Step

The planned Week 6 activation comparison is now complete for final checkpoints. The plan can now move to Week 7:

- Leave-one-subject-out generalization.
- Limited-calibration adaptation for at least EEGNet and Deep4Net.
- Test whether NeuroMFA metrics predict target-subject transfer or calibration efficiency.

## Graph Definition Status

The implementation plan defines three graph variants:

| Graph | Meaning | Current status |
| --- | --- | --- |
| Graph A | Filter-level weight NIN without EEG input nodes | Implemented as an available mode, but not yet run as the systematic ablation |
| Graph B | Input-augmented weight NIN with EEG/input nodes | Used as the default weight-NeuroMFA graph so far through `include_inputs_in_graph=True` |
| Graph C | Activation-based NIN from validation activations | Implemented and run across all Experiment 1 final checkpoints |

Important clarification:

The main Experiment 1 weight analyses used Graph B, not pure Graph A. This is reasonable because the plan explicitly says input-augmented graphs are useful for EEG decoders, but it means the pure filter-level Graph A ablation still remains open. We should not claim that all three graph variants have been fully compared until Graph A without input nodes is run over the same Experiment 1 checkpoints.

## Experiment 2 LOSO Progress

Status: Experiment 2 implementation started and first controlled tranche complete.

Experiment 2 corresponds to the first part of the Week 7 plan:

- Train on source subjects.
- Validate on a held-out subset of source-subject windows.
- Test on the held-out target subject.
- Start with EEGNet and Deep4Net.

Implementation artifacts:

- `src/neuromfabci/data/bnci.py`
  - Added `build_bnci_loso_loaders`.
- `src/neuromfabci/train/run_experiment2_loso.py`
  - Added the LOSO training runner.
- `src/neuromfabci/analysis/summarize_experiment2.py`
  - Added LOSO summary-table generation.

### Experiment 2 Tranche 1

Command:

```powershell
python -m neuromfabci.train.run_experiment2_loso --held-out-subjects 1 --models eegnet deep4net --seeds 1 --epochs 20 --batch-size 64 --output-dir results/experiment2_loso_tranche1 --skip-existing
```

Summary command:

```powershell
python -m neuromfabci.analysis.summarize_experiment2 results/experiment2_loso_tranche1
```

Output artifacts:

- `results/experiment2_loso_tranche1/summary.jsonl`
- `results/experiment2_loso_tranche1/tables/experiment2_loso_per_run.csv`
- `results/experiment2_loso_tranche1/tables/experiment2_loso_by_model.csv`
- `results/experiment2_loso_tranche1/tables/experiment2_loso_summary.json`

Data split:

- Held-out subject: 1
- Source subjects: 2-9
- Sessions included: `0train`, `1test`
- Train windows: 3,686
- Validation windows: 922
- Target test windows: 576

Results:

| Held-out subject | Model | Seed | Epochs | Source validation balanced accuracy | Target test balanced accuracy | Generalization gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | EEGNet | 1 | 20 | 0.5730 | 0.5938 | -0.0208 |
| 1 | Deep4Net | 1 | 20 | 0.4956 | 0.6493 | -0.1537 |

Interpretation:

The LOSO path is working on real BNCI data. Both models are above four-class chance on the held-out target subject after only 20 epochs. Deep4Net is stronger on this first target-subject tranche, despite lower source-validation accuracy. That source-validation/test mismatch is exactly why Experiment 2 matters: source-subject validation may not rank models the same way as target-subject transfer.

Scaling note:

The tranche took substantially longer than Experiment 1 per run because each model trains on eight source subjects rather than one subject. The full planned 9 held-out subjects x 2 models x 5 seeds x 100 epochs grid is likely a much larger compute job than Experiment 1. The next practical step is to expand deliberately, probably to all held-out subjects with one seed and 20 epochs before launching the full 90-run, 100-epoch version.

### Experiment 2 Tranche 2: All Held-Out Subjects, Seed 1, 20 Epochs

Command:

```powershell
python -m neuromfabci.train.run_experiment2_loso --held-out-subjects 1 2 3 4 5 6 7 8 9 --models eegnet deep4net --seeds 1 --epochs 20 --batch-size 64 --output-dir results/experiment2_loso_seed1_e20 --skip-existing
```

Summary command:

```powershell
python -m neuromfabci.analysis.summarize_experiment2 results/experiment2_loso_seed1_e20
```

Output artifacts:

- `results/experiment2_loso_seed1_e20/summary.jsonl`
- `results/experiment2_loso_seed1_e20/tables/experiment2_loso_per_run.csv`
- `results/experiment2_loso_seed1_e20/tables/experiment2_loso_by_model.csv`
- `results/experiment2_loso_seed1_e20/tables/experiment2_loso_summary.json`
- `results/experiment2_loso_seed1_e20/loso_seed1_e20_stdout.log`
- `results/experiment2_loso_seed1_e20/loso_seed1_e20_stderr.log`

Completion check:

- Expected runs: 18
- Completed runs in `summary.jsonl`: 18
- Held-out subjects present: 1-9
- Models present: EEGNet, Deep4Net
- Seeds present: 1

Model-level summary:

| Model | Runs | Mean target test balanced accuracy | Std target test balanced accuracy | Mean source validation balanced accuracy | Mean generalization gap | Mean weight spectrum width | Mean weight alpha peak | Mean weight R2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EEGNet | 9 | 0.4610 | 0.1583 | 0.5886 | 0.1276 | 4.1308 | 3.3920 | 0.9091 |
| Deep4Net | 9 | 0.4425 | 0.1641 | 0.5192 | 0.0767 | 2.4746 | 2.6621 | 0.8838 |

Per-target results:

| Held-out subject | EEGNet target BA | Deep4Net target BA | Better model |
| ---: | ---: | ---: | --- |
| 1 | 0.5938 | 0.6493 | Deep4Net |
| 2 | 0.3142 | 0.3038 | EEGNet |
| 3 | 0.6597 | 0.6528 | EEGNet |
| 4 | 0.3767 | 0.3177 | EEGNet |
| 5 | 0.2500 | 0.2483 | EEGNet |
| 6 | 0.3299 | 0.3542 | Deep4Net |
| 7 | 0.3924 | 0.3264 | EEGNet |
| 8 | 0.6094 | 0.6128 | Deep4Net |
| 9 | 0.6233 | 0.5174 | EEGNet |

Interpretation:

This tranche confirms that the LOSO transfer problem is much harder and more variable than Experiment 1. EEGNet is slightly stronger on average, but both models have large target-subject variance. Subjects 1, 3, 8, and 9 transfer well. Subjects 2, 4, 5, 6, and 7 are much weaker, with subject 5 essentially at chance for both models.

The source-validation scores do not reliably predict target transfer. For example, EEGNet has source-validation balanced accuracy above 0.61 for held-out subjects 2, 5, and 6, but target balanced accuracy is only 0.3142, 0.2500, and 0.3299. This supports the premise of Experiment 2: source-domain validation is not enough to characterize target-subject generalization.

Updated scaling note:

This 18-run, 20-epoch tranche completed successfully and is a better basis for scaling than the two-run smoke test. The full 90-run, 100-epoch grid is still a large compute job because it multiplies this tranche by 25 in total epoch-runs. The next decision is whether to run:

- a wider seed sweep at 20 epochs, or
- the full 100-epoch LOSO grid.

Given the subject variability, a 5-seed 20-epoch grid is probably the more informative next step before paying for 100 epochs everywhere.

### Experiment 2 Tranche 3: Five-Seed 20-Epoch LOSO Sweep

Status: complete.

Launch preparation:

The completed seed-1 tranche was copied into a new output directory so the expanded run can reuse the existing 18 seed-1 results instead of retraining them.

Seeded output directory:

- `results/experiment2_loso_5seed_e20`

Launch command:

```powershell
python -m neuromfabci.train.run_experiment2_loso --held-out-subjects 1 2 3 4 5 6 7 8 9 --models eegnet deep4net --seeds 1 2 3 4 5 --epochs 20 --batch-size 64 --output-dir results/experiment2_loso_5seed_e20 --skip-existing
```

Log files:

- `results/experiment2_loso_5seed_e20/loso_5seed_e20_stdout.log`
- `results/experiment2_loso_5seed_e20/loso_5seed_e20_stderr.log`

Completion check:

- Expected runs: 90
- Completed runs in `summary.jsonl`: 90
- Held-out subjects present: 1-9
- Models present: EEGNet, Deep4Net
- Seeds present: 1-5

Summary command:

```powershell
python -m neuromfabci.analysis.summarize_experiment2 results/experiment2_loso_5seed_e20
```

Summary artifacts:

- `results/experiment2_loso_5seed_e20/tables/experiment2_loso_per_run.csv`
- `results/experiment2_loso_5seed_e20/tables/experiment2_loso_by_model.csv`
- `results/experiment2_loso_5seed_e20/tables/experiment2_loso_summary.json`

Model-level summary:

| Model | Runs | Mean target test balanced accuracy | Std target test balanced accuracy | Mean source validation balanced accuracy | Mean generalization gap | Mean weight spectrum width | Mean weight alpha peak | Mean weight R2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EEGNet | 45 | 0.4753 | 0.1566 | 0.5936 | 0.1183 | 4.3716 | 3.6583 | 0.9092 |
| Deep4Net | 45 | 0.4315 | 0.1405 | 0.5077 | 0.0763 | 2.6903 | 2.6512 | 0.8781 |

Per-target five-seed averages:

| Held-out subject | EEGNet mean target BA | Deep4Net mean target BA | Stronger model |
| ---: | ---: | ---: | --- |
| 1 | 0.6302 | 0.5983 | EEGNet |
| 2 | 0.3472 | 0.3063 | EEGNet |
| 3 | 0.6851 | 0.6146 | EEGNet |
| 4 | 0.3840 | 0.3441 | EEGNet |
| 5 | 0.2691 | 0.2576 | EEGNet |
| 6 | 0.3247 | 0.3611 | Deep4Net |
| 7 | 0.3903 | 0.3042 | EEGNet |
| 8 | 0.6358 | 0.5698 | EEGNet |
| 9 | 0.6115 | 0.5274 | EEGNet |

Interpretation:

The five-seed sweep confirms that weak LOSO target subjects are not mainly a seed-selection artifact. Subjects 2, 4, 5, 6, and 7 remain difficult across seeds, while subjects 1, 3, 8, and 9 remain strong. EEGNet is stronger overall in this 20-epoch LOSO setting, but both models show large subject-level variance.

This resolves the main decision point before Experiment 3. Longer LOSO pretraining may still be useful later, but the next plan-aligned experiment is limited-calibration adaptation: test whether a small amount of target-subject training data can rescue the weak target subjects and whether NeuroMFA metrics predict that calibration efficiency.

## Experiment 3 Limited-Calibration Adaptation

Status: implementation started; smoke tranche complete.

Experiment 3 is the next planned experiment after LOSO. It is not a detour from the plan. The purpose is to test whether weak held-out subjects from Experiment 2 can be rescued with a small amount of target-subject training data.

Implementation artifacts:

- `src/neuromfabci/data/bnci.py`
  - Added `build_bnci_calibration_data`.
  - Added `build_target_calibration_loaders`.
  - Calibration samples are selected stratified by class so 5% calibration still includes all four motor-imagery classes when possible.
- `src/neuromfabci/train/run_experiment3_calibration.py`
  - Added source pretraining plus target calibration runner.
  - Pretrains once per held-out subject/model/seed.
  - Reuses the source checkpoint across calibration fractions.
- `src/neuromfabci/analysis/summarize_experiment3.py`
  - Added calibration curve summary tables.

Design now implemented:

- Source pretraining:
  - Train on all non-target subjects.
  - Validate on a held-out subset of source-subject windows.
- Target calibration:
  - Select a stratified fraction of the target subject's `0train` session.
  - Fine-tune from the source-pretrained checkpoint.
  - Test on the target subject's `1test` session.
- Calibration fractions:
  - 0%, 5%, 10%, 25%, 50%, 100%

### Experiment 3 Smoke Tranche

Command:

```powershell
python -m neuromfabci.train.run_experiment3_calibration --held-out-subjects 5 --models eegnet --seeds 1 --calibration-fractions 0 0.05 0.10 --pretrain-epochs 5 --adaptation-epochs 3 --batch-size 64 --output-dir results/experiment3_calibration_smoke_s5_eegnet --skip-existing
```

Summary command:

```powershell
python -m neuromfabci.analysis.summarize_experiment3 results/experiment3_calibration_smoke_s5_eegnet
```

Output artifacts:

- `results/experiment3_calibration_smoke_s5_eegnet/summary.jsonl`
- `results/experiment3_calibration_smoke_s5_eegnet/tables/experiment3_calibration_per_run.csv`
- `results/experiment3_calibration_smoke_s5_eegnet/tables/experiment3_calibration_by_fraction.csv`
- `results/experiment3_calibration_smoke_s5_eegnet/tables/experiment3_calibration_summary.json`

Smoke results:

| Held-out subject | Model | Seed | Pretrain epochs | Adaptation epochs | Calibration fraction | Calibration windows | Target test BA | Gain over zero-shot |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | EEGNet | 1 | 5 | 0 | 0% | 0 | 0.2847 | 0.0000 |
| 5 | EEGNet | 1 | 5 | 3 | 5% | 16 | 0.2917 | 0.0069 |
| 5 | EEGNet | 1 | 5 | 3 | 10% | 28 | 0.2917 | 0.0069 |

Interpretation:

The calibration path is technically working: it pretrains on source subjects, selects target calibration windows, fine-tunes, evaluates on the target test session, writes per-fraction outputs, and summarizes the calibration curve. This smoke run used intentionally short training, so the small gain should not be interpreted as a final adaptation result.

Next Experiment 3 step:

Run a real seed-1 calibration tranche on the weak LOSO targets first. The most useful initial targets are subjects 2, 5, and 7, because the five-seed LOSO sweep showed they remain weak across seeds.

### Experiment 3 Tranche 1: Weak Targets, Seed 1

Status: complete.

Launch command:

```powershell
python -m neuromfabci.train.run_experiment3_calibration --held-out-subjects 2 5 7 --models eegnet deep4net --seeds 1 --calibration-fractions 0 0.05 0.10 0.25 0.50 1.0 --pretrain-epochs 20 --adaptation-epochs 10 --batch-size 64 --output-dir results/experiment3_calibration_weak_targets_seed1 --skip-existing
```

Output directory:

- `results/experiment3_calibration_weak_targets_seed1`

Log files:

- `results/experiment3_calibration_weak_targets_seed1/calibration_weak_targets_stdout.log`
- `results/experiment3_calibration_weak_targets_seed1/calibration_weak_targets_stderr.log`

Planned run count:

- 3 weak held-out subjects: 2, 5, 7
- 2 models: EEGNet, Deep4Net
- 1 seed
- 6 calibration fractions: 0%, 5%, 10%, 25%, 50%, 100%
- Total calibration rows: 36

Last checked:

- Completed calibration rows in `summary.jsonl`: 36 / 36
- Training process is no longer running.

Summary command:

```powershell
python -m neuromfabci.analysis.summarize_experiment3 results/experiment3_calibration_weak_targets_seed1
```

Summary artifacts:

- `results/experiment3_calibration_weak_targets_seed1/tables/experiment3_calibration_per_run.csv`
- `results/experiment3_calibration_weak_targets_seed1/tables/experiment3_calibration_by_fraction.csv`
- `results/experiment3_calibration_weak_targets_seed1/tables/experiment3_calibration_summary.json`

Model-level calibration curves:

| Model | Calibration fraction | Mean calibration windows | Mean target BA | Mean gain over zero-shot |
| --- | ---: | ---: | ---: | ---: |
| Deep4Net | 0% | 0 | 0.2882 | 0.0000 |
| Deep4Net | 5% | 16 | 0.3368 | 0.0486 |
| Deep4Net | 10% | 28 | 0.3113 | 0.0231 |
| Deep4Net | 25% | 72 | 0.3310 | 0.0428 |
| Deep4Net | 50% | 144 | 0.3495 | 0.0613 |
| Deep4Net | 100% | 288 | 0.3900 | 0.1019 |
| EEGNet | 0% | 0 | 0.3090 | 0.0000 |
| EEGNet | 5% | 16 | 0.3125 | 0.0035 |
| EEGNet | 10% | 28 | 0.2963 | -0.0127 |
| EEGNet | 25% | 72 | 0.3287 | 0.0197 |
| EEGNet | 50% | 144 | 0.3056 | -0.0035 |
| EEGNet | 100% | 288 | 0.3090 | 0.0000 |

Per-target highlights:

- Subject 2:
  - Deep4Net improves from 0.3056 to 0.4063 at 100% calibration.
  - EEGNet does not improve; 100% calibration drops from 0.3125 to 0.2813.
- Subject 5:
  - Deep4Net improves from 0.2500 to 0.3125 at 100% calibration.
  - EEGNet improves only slightly from 0.2500 to 0.2604 at 100% calibration.
- Subject 7:
  - Deep4Net improves from 0.3090 to 0.4549 at 50% calibration and 0.4514 at 100%.
  - EEGNet improves from 0.3646 to 0.4063 at 25%, but higher calibration fractions do not improve further.

Interpretation:

Experiment 3 is now producing meaningful adaptation results. For the weak target subjects, Deep4Net benefits much more from calibration than EEGNet in this seed-1 tranche. The strongest effect is subject 7 / Deep4Net, where only 5% target calibration already improves target balanced accuracy by 0.0903 and 50% calibration improves it by 0.1458.

This is not yet a final Experiment 3 result because it is only one seed and only three target subjects. It does, however, validate the core premise of Experiment 3: limited target calibration can rescue some LOSO failures, and the effect is model- and subject-dependent.

### Experiment 3 Full Grid

Status: complete.

Goal:

Fully complete Experiment 3 across all BNCI2014_001 held-out subjects, EEGNet and Deep4Net, seeds 1-5, and all planned calibration fractions.

Efficiency note:

The completed Experiment 2 LOSO checkpoint grid is being used as a source-pretraining cache. This is valid because Experiment 2 and Experiment 3 use the same source-subject train/validation setup for the pretrained model. Experiment 3 still re-evaluates the cached source model on the target subject's `1test` session and writes Experiment 3-specific pretrain summaries.

Seeded rows:

The completed weak-target seed-1 tranche was copied into the full output directory before launch.

- Seeded calibration rows: 36
- Full expected calibration rows: 540

Launch command:

```powershell
python -m neuromfabci.train.run_experiment3_calibration --held-out-subjects 1 2 3 4 5 6 7 8 9 --models eegnet deep4net --seeds 1 2 3 4 5 --calibration-fractions 0 0.05 0.10 0.25 0.50 1.0 --pretrain-epochs 20 --adaptation-epochs 10 --batch-size 64 --output-dir results/experiment3_calibration_full --pretrain-cache-root results/experiment2_loso_5seed_e20 --skip-existing
```

Output directory:

- `results/experiment3_calibration_full`

Log files:

- `results/experiment3_calibration_full/experiment3_full_stdout.log`
- `results/experiment3_calibration_full/experiment3_full_stderr.log`

Last checked:

- Completed calibration rows in `summary.jsonl`: 540 / 540
- Unique subject/model/seed/fraction combinations: 540 / 540
- Duplicate combinations: 0
- Held-out subjects present: 1-9
- Models present: EEGNet, Deep4Net
- Seeds present: 1-5
- Calibration fractions present: 0%, 5%, 10%, 25%, 50%, 100%

Summary command:

```powershell
python -m neuromfabci.analysis.summarize_experiment3 results/experiment3_calibration_full
```

Summary artifacts:

- `results/experiment3_calibration_full/tables/experiment3_calibration_per_run.csv`
- `results/experiment3_calibration_full/tables/experiment3_calibration_by_fraction.csv`
- `results/experiment3_calibration_full/tables/experiment3_calibration_summary.json`

Full-grid model-level calibration curves:

| Model | Calibration fraction | Runs | Mean calibration windows | Mean target BA | Mean gain over zero-shot |
| --- | ---: | ---: | ---: | ---: | ---: |
| Deep4Net | 0% | 45 | 0 | 0.4209 | 0.0000 |
| Deep4Net | 5% | 45 | 16 | 0.4579 | 0.0370 |
| Deep4Net | 10% | 45 | 28 | 0.4686 | 0.0477 |
| Deep4Net | 25% | 45 | 72 | 0.4735 | 0.0526 |
| Deep4Net | 50% | 45 | 144 | 0.5029 | 0.0819 |
| Deep4Net | 100% | 45 | 288 | 0.5323 | 0.1113 |
| EEGNet | 0% | 45 | 0 | 0.4680 | 0.0000 |
| EEGNet | 5% | 45 | 16 | 0.4749 | 0.0069 |
| EEGNet | 10% | 45 | 28 | 0.4819 | 0.0140 |
| EEGNet | 25% | 45 | 72 | 0.4987 | 0.0307 |
| EEGNet | 50% | 45 | 144 | 0.5062 | 0.0382 |
| EEGNet | 100% | 45 | 288 | 0.5295 | 0.0615 |

Interpretation:

Experiment 3 is complete as the planned full limited-calibration adaptation grid. Across all held-out subjects and seeds, calibration improves target-subject balanced accuracy for both EEGNet and Deep4Net. Deep4Net starts lower at zero-shot transfer but gains more from calibration, improving by 0.1113 balanced-accuracy points at 100% target calibration. EEGNet starts higher at zero-shot transfer and still improves, but with a smaller 100% calibration gain of 0.0615.

This result supports the plan's Week 7 premise: limited target-subject calibration is a meaningful continuation after LOSO transfer, not a separate detour. The effect is stronger for Deep4Net, while EEGNet remains the better zero-shot transfer model in the full-grid average.

Verification:

- Coverage audit: 540 raw rows, 540 unique combinations, 0 duplicates, 0 missing planned combinations.
- Summary artifacts exist and were regenerated after completion.
- Test suite command: `python -m pytest`
- Test suite result: 12 passed.

### Experiment 3 NeuroMFA Calibration-Efficiency Analysis

Status: complete.

Important correction:

The calibration grid alone did not fully close Experiment 3. The implementation plan also asks whether NeuroMFA metrics predict how much target-subject data a decoder needs. That analysis has now been added and run on the completed full grid.

Implementation artifact:

- `src/neuromfabci/analysis/experiment3_calibration_efficiency.py`

Command:

```powershell
python -m neuromfabci.analysis.experiment3_calibration_efficiency results\experiment3_calibration_full
```

Output artifacts:

- `results/experiment3_calibration_full/calibration_efficiency/experiment3_calibration_efficiency_features.csv`
- `results/experiment3_calibration_full/calibration_efficiency/experiment3_calibration_efficiency_correlations.csv`
- `results/experiment3_calibration_full/calibration_efficiency/experiment3_calibration_efficiency_partial_regressions.csv`
- `results/experiment3_calibration_full/calibration_efficiency/experiment3_calibration_efficiency_summary.json`

Analysis coverage:

- Calibration curves analyzed: 90
- Held-out subjects: 1-9
- Models: EEGNet, Deep4Net
- Seeds: 1-5
- Source NeuroMFA predictors:
  - `source_spectrum_width`
  - `source_alpha_peak`
  - `source_mean_r2`
- Baseline predictors:
  - `source_validation_balanced_accuracy`
  - `zero_shot_target_balanced_accuracy`
- Calibration-efficiency outcomes:
  - Gain at 5%, 10%, 25%, 50%, and 100% calibration
  - Best gain over the calibration curve
  - Area under the gain curve
  - Area under the target balanced-accuracy curve
  - Calibration windows needed to reach 90% of full-calibration gain
  - Calibration windows needed to reach 0.50 and 0.60 balanced accuracy

Key results:

| Analysis | Predictor | Outcome | Scope | n | Spearman r | p-value | BH-adjusted p |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Strongest source-NeuroMFA correlation | `source_spectrum_width` | windows to BA 0.60 | EEGNet | 20 | -0.4484 | 0.0474 | 0.1776 |
| Overall source-NeuroMFA signal | `source_mean_r2` | full-calibration gain | Overall | 90 | -0.2848 | 0.0065 | 0.0519 |
| Overall source-NeuroMFA signal | `source_mean_r2` | gain AUC | Overall | 90 | -0.2835 | 0.0068 | 0.0519 |
| Strongest baseline correlation | zero-shot target BA | target-BA AUC | Deep4Net | 45 | 0.9231 | 1.83e-19 | 1.51e-17 |

Partial-regression summary:

| Control set | Predictor | Outcome | n | Coefficient | p-value | BH-adjusted p |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Baseline controls, no subject fixed effects | `source_mean_r2` | gain at 25% calibration | 90 | -0.0268 | 0.1269 | 0.9087 |
| Strict controls with subject fixed effects | `source_mean_r2` | gain at 25% calibration | 90 | -0.0265 | 0.0465 | 0.9087 |

Interpretation:

Experiment 3 now answers the calibration-efficiency part of the plan. The answer is mostly negative or weak: source NeuroMFA metrics show some suggestive univariate relationships with calibration need and calibration gain, especially `source_mean_r2`, but these signals are fragile after multiple-comparison correction and do not provide a robust independent predictor beyond ordinary baselines. Zero-shot target performance is a much stronger predictor of the calibration curve.

The conservative claim is therefore:

- Limited target calibration clearly improves target-subject performance.
- Deep4Net benefits more from calibration than EEGNet in the full-grid average.
- Current source weight-NeuroMFA metrics do not robustly predict how much target-subject data a decoder needs after baseline controls.
- This does not rule out stronger signals from activation-NeuroMFA, richer training-dynamics features, or a larger dataset, but the Experiment 3 result itself should not be oversold.

Verification:

- Experiment 3 calibration-efficiency analysis completed over all 90 subject/model/seed calibration curves.
- Test suite command after adding the analysis: `python -m pytest`
- Test suite result: 12 passed.

## Week 8 Controls

### Shuffled-Weight NeuroMFA Control

Status: first pass complete on Experiment 1 final checkpoints.

Purpose:

Test whether the Experiment 1 weight-NeuroMFA signal depends on learned organization, or whether similar metrics appear after destroying within-layer weight arrangement while preserving each layer's weight-value distribution.

Implementation artifact:

- `src/neuromfabci/analysis/experiment1_shuffled_weight_control.py`

Design:

- Source grid: `results/experiment1_cross_session_full_e100`
- Runs analyzed: 135 final checkpoints
- Models: EEGNet, ShallowConvNet, Deep4Net
- Subjects: 1-9
- Seeds: 1-5
- Shuffle samples: 3 per final checkpoint
- Shuffle method:
  - Load the trained final checkpoint.
  - For every supported Conv/Linear layer, randomly permute the values inside that layer's weight tensor.
  - Preserve each layer's marginal weight distribution and tensor shape.
  - Recompute the same input-augmented weight NeuroMFA graph and metrics.

Command:

```powershell
python -m neuromfabci.analysis.experiment1_shuffled_weight_control results\experiment1_cross_session_full_e100 --n-shuffles 3
```

Output artifacts:

- `results/experiment1_cross_session_full_e100/controls/shuffled_weights/experiment1_shuffled_weight_samples.jsonl`
- `results/experiment1_cross_session_full_e100/controls/shuffled_weights/experiment1_shuffled_weight_samples.csv`
- `results/experiment1_cross_session_full_e100/controls/shuffled_weights/experiment1_shuffled_weight_features.csv`
- `results/experiment1_cross_session_full_e100/controls/shuffled_weights/experiment1_shuffled_weight_by_model.csv`
- `results/experiment1_cross_session_full_e100/controls/shuffled_weights/experiment1_shuffled_weight_correlations.csv`
- `results/experiment1_cross_session_full_e100/controls/shuffled_weights/experiment1_shuffled_weight_summary.json`

Model-level real-vs-shuffled comparison:

| Model | Runs | Real spectrum width | Shuffled spectrum width | Real - shuffled | Real-vs-shuffle z | Real alpha peak | Shuffled alpha peak | Real - shuffled | Real-vs-shuffle z |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Deep4Net | 45 | 2.2368 | 2.2173 | 0.0195 | 3.0259 | 2.5438 | 2.5340 | 0.0098 | 0.8523 |
| EEGNet | 45 | 4.4264 | 4.3786 | 0.0478 | 0.7232 | 3.5973 | 3.6739 | -0.0766 | -2.5940 |
| ShallowConvNet | 45 | 5.0668 | 4.5665 | 0.5003 | 9.4419 | 5.1140 | 4.7665 | 0.3474 | 9.2476 |

Correlation checks:

| Predictor kind | Scope | Metric | Spearman r with test BA | p-value |
| --- | --- | --- | ---: | ---: |
| Real NeuroMFA | Deep4Net | alpha peak | 0.4905 | 0.000625 |
| Real NeuroMFA | Overall | alpha peak | 0.4559 | 2.75e-08 |
| Shuffled NeuroMFA | Overall | alpha peak | 0.5036 | 4.78e-10 |
| Real-minus-shuffled | ShallowConvNet | mean R2 | -0.4006 | 0.00640 |
| Real-vs-shuffle z | Overall | alpha peak | 0.3121 | 0.000228 |

Interpretation:

This control is useful, but it complicates the story. ShallowConvNet's real weight graph is clearly more structurally broad than its shuffled controls, especially for spectrum width and alpha peak. Deep4Net shows a smaller real-vs-shuffled spectrum-width elevation. EEGNet's real alpha peak is lower than its shuffled control on average.

However, the strongest pooled shuffled-metric correlation with test accuracy is also high. That means a naive pooled NeuroMFA/performance correlation is not enough evidence for learned organization; architecture-level structure and layer-wise weight distributions still carry strong signal even after within-layer shuffling. The stronger claim must therefore rely on within-model effects, real-vs-shuffled differences, training dynamics, or additional controls rather than pooled final-checkpoint correlations alone.

Current control conclusion:

- The shuffled-weight control does not invalidate the pipeline.
- It does weaken any broad claim that pooled final weight-NeuroMFA directly reflects learned BCI-relevant organization.
- It supports a narrower claim: some architecture-specific learned structure, most clearly in ShallowConvNet, is distinguishable from layer-wise shuffled controls.
- More controls are still needed, especially label-shuffled training and possibly random-initialization controls.

Verification:

- Shuffled control samples: 405
- Final checkpoints analyzed: 135
- Test suite command after adding the control: `python -m pytest`
- Test suite result: 12 passed.

### Label-Shuffled Training Control

Status: seed-1 all-subject pass complete.

Purpose:

Test whether decoders trained on randomized labels still produce plausible NeuroMFA metrics. This is a stronger failure control than shuffled weights because the model actually trains, but the supervised target no longer matches the EEG task.

Implementation artifacts:

- `src/neuromfabci/train/run_label_shuffle_control.py`
- `src/neuromfabci/analysis/summarize_label_shuffle_control.py`

Design:

- Subject: 1
- Models: EEGNet, ShallowConvNet, Deep4Net
- Seed: 1
- Epochs: 20
- Training labels: shuffled by a fixed permutation
- Validation/test labels: left unchanged
- Comparison reference: matching real Experiment 1 epoch-20 NeuroMFA metrics from `results/experiment1_cross_session_full_e100`

Commands:

```powershell
python -m neuromfabci.train.run_label_shuffle_control --subjects 1 --models eegnet shallowconvnet deep4net --seeds 1 --epochs 20 --batch-size 64 --output-dir results\controls\label_shuffle_s1_allmodels_seed1_e20 --skip-existing
python -m neuromfabci.analysis.summarize_label_shuffle_control results\controls\label_shuffle_s1_allmodels_seed1_e20 --real-experiment-root results\experiment1_cross_session_full_e100
```

Output artifacts:

- `results/controls/label_shuffle_s1_allmodels_seed1_e20/summary.jsonl`
- `results/controls/label_shuffle_s1_allmodels_seed1_e20/tables/label_shuffle_per_run.csv`
- `results/controls/label_shuffle_s1_allmodels_seed1_e20/tables/label_shuffle_by_model.csv`
- `results/controls/label_shuffle_s1_allmodels_seed1_e20/tables/label_shuffle_summary.json`

Results:

| Model | Shuffled-train BA | True validation BA | True test BA | Control spectrum width | Real epoch-20 spectrum width | Control alpha peak | Real epoch-20 alpha peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EEGNet | 0.4700 | 0.3077 | 0.2951 | 4.7988 | 4.5121 | 4.0021 | 3.7717 |
| ShallowConvNet | 0.8203 | 0.2922 | 0.2847 | 4.4002 | 4.4621 | 4.5964 | 4.6772 |
| Deep4Net | 0.4722 | 0.3326 | 0.2708 | 2.1137 | 2.1273 | 2.4856 | 2.4889 |

Interpretation:

The control behaves as intended. All three label-shuffled models are near chance on true held-out test labels, so the shuffled-label condition breaks meaningful BCI decoding. ShallowConvNet can strongly fit the shuffled training labels, reaching 0.8203 balanced accuracy on the randomized training target, but this does not transfer to true validation or test labels.

The NeuroMFA result is more nuanced. Deep4Net and ShallowConvNet have label-shuffled NeuroMFA metrics close to their matching real epoch-20 metrics, while EEGNet's label-shuffled spectrum width and alpha peak are higher than the real epoch-20 values in this subject/seed. This reinforces the control lesson from shuffled weights: some NeuroMFA metrics can be produced by architecture and optimization dynamics even when task learning is invalid. The strongest project claims should therefore emphasize validated decoding performance plus controlled NeuroMFA differences, not NeuroMFA values alone.

First-pass limitation now resolved:

This one-subject scoped pass validated the implementation and exposed the failure mode. It has now been followed by the seed-1 all-subject grid below, so the stronger interpretation should use the expanded 27-run result rather than this initial 3-run check.

Verification:

- Label-shuffled runs completed: 3
- Summary artifacts generated.
- Test suite command after adding the control: `python -m pytest`
- Test suite result: 12 passed.

### Label-Shuffled Training Control: Seed-1 All-Subject Grid

Status: complete.

The scoped label-shuffle pass was expanded to the planned seed-1 BNCI grid:

- Subjects: 1-9
- Models: EEGNet, ShallowConvNet, Deep4Net
- Seed: 1
- Epochs: 20
- Total runs: 27

Subject 1 was copied from the scoped first pass into the expanded output directory, and the runner used `--skip-existing` to train the remaining 24 runs.

Commands:

```powershell
python -m neuromfabci.train.run_label_shuffle_control --subjects 1 2 3 4 5 6 7 8 9 --models eegnet shallowconvnet deep4net --seeds 1 --epochs 20 --batch-size 64 --output-dir results\controls\label_shuffle_seed1_e20 --skip-existing
python -m neuromfabci.analysis.summarize_label_shuffle_control results\controls\label_shuffle_seed1_e20 --real-experiment-root results\experiment1_cross_session_full_e100
```

Output artifacts:

- `results/controls/label_shuffle_seed1_e20/summary.jsonl`
- `results/controls/label_shuffle_seed1_e20/tables/label_shuffle_per_run.csv`
- `results/controls/label_shuffle_seed1_e20/tables/label_shuffle_by_model.csv`
- `results/controls/label_shuffle_seed1_e20/tables/label_shuffle_summary.json`

Coverage check:

- Completed rows: 27 / 27
- Unique subject/model/seed combinations: 27 / 27
- Duplicate combinations: 0
- Subjects present: 1-9
- Models present: EEGNet, ShallowConvNet, Deep4Net
- Seeds present: 1

Model-level results:

| Model | Runs | Shuffled-train BA | True validation BA | True test BA | Real epoch-20 validation BA | Control spectrum width | Real epoch-20 spectrum width | Control alpha peak | Real epoch-20 alpha peak | Control mean R2 | Real epoch-20 mean R2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Deep4Net | 9 | 0.5117 | 0.2536 | 0.2793 | 0.2986 | 2.1310 | 2.1342 | 2.4863 | 2.4891 | 0.8764 | 0.8756 |
| EEGNet | 9 | 0.4416 | 0.3087 | 0.2851 | 0.3192 | 4.7115 | 4.6912 | 3.9329 | 3.9178 | 0.9096 | 0.9108 |
| ShallowConvNet | 9 | 0.7749 | 0.2734 | 0.2654 | 0.5317 | 4.5510 | 4.5294 | 4.7084 | 4.7041 | 0.8360 | 0.8385 |

Interpretation:

The all-subject label-shuffle control makes the caution much stronger. True test balanced accuracy stays near chance for every model average, confirming that shuffled labels break meaningful BCI decoding. ShallowConvNet memorizes the shuffled training labels best, but its true validation/test scores collapse.

The key NeuroMFA result is that final epoch-20 weight-NeuroMFA metrics are almost unchanged by label shuffling at the model-average level. For example, Deep4Net control spectrum width is 2.1310 versus 2.1342 in real training; EEGNet is 4.7115 versus 4.6912; ShallowConvNet is 4.5510 versus 4.5294. Alpha peak and mean R2 are similarly close.

This is a strong negative control result for final weight-NeuroMFA metrics. It suggests that these final weight-graph summaries are dominated by architecture and generic optimization dynamics, not necessarily meaningful EEG decoding. This is consistent with earlier findings:

- Final weight-NeuroMFA did not add robust independent predictive value after controls.
- Shuffled-weight controls retained substantial architecture/performance signal.
- Experiment 1 dynamics features were more promising than final static metrics.

Updated claim discipline:

- Do not claim that final weight-NeuroMFA alone captures task-relevant learned EEG structure.
- The strongest remaining positive result is the Experiment 1 training-dynamics signal, not the final static metric.
- Activation-NeuroMFA, dynamics features, and real-vs-control differences are better candidates for the final report than raw final weight spectra.

Verification:

- Test suite command after the expanded control: `python -m pytest`
- Test suite result: 12 passed.

## Week 8 Figure Set

Status: complete first report-ready PNG pass.

Purpose:

Create a reproducible set of figures from the completed BNCI experiments and controls so the report and presentation can use stable artifacts instead of ad hoc screenshots or manually assembled plots.

Implementation artifact:

- `src/neuromfabci/analysis/generate_week8_figures.py`

Command:

```powershell
python -m neuromfabci.analysis.generate_week8_figures --output-dir results\week8_figures --format png
```

Output directory:

- `results/week8_figures`

Generated figures:

| Figure | File | Purpose |
| --- | --- | --- |
| 1 | `fig01_experiment1_dynamics_partial.png` | Controlled Experiment 1 dynamics regression coefficients |
| 2 | `fig02_experiment1_seed_selection.png` | Epoch-20 seed-selection strategy comparison |
| 3 | `fig03_shuffled_weight_control.png` | Real vs layer-shuffled final weight-NeuroMFA metrics |
| 4 | `fig04_label_shuffle_control.png` | Label-shuffled performance collapse and similar spectrum width |
| 5 | `fig05_experiment2_loso_by_subject.png` | LOSO target-subject transfer by held-out subject |
| 6 | `fig06_experiment3_calibration_curves.png` | Limited-calibration adaptation curves |
| 7 | `fig07_experiment3_efficiency_correlations.png` | Source NeuroMFA vs calibration-efficiency correlations |

Manifest:

- `results/week8_figures/week8_figure_manifest.json`

Audit:

- All seven PNG files were generated.
- Image dimensions were checked with PIL.
- File sizes are nonzero and plausible.
- `fig04_label_shuffle_control.png` was opened visually and is readable/nonblank.

Interpretation:

The figure set now reflects the corrected project story:

- The most defensible positive NeuroMFA result is the Experiment 1 dynamics signal.
- Final static weight-NeuroMFA is weakened by both shuffled-weight and label-shuffled controls.
- Experiment 2 shows large target-subject transfer variability.
- Experiment 3 shows calibration improves performance, but source weight-NeuroMFA is a weak predictor of calibration efficiency.

Verification:

- Test suite command after adding the figure generator: `python -m pytest`
- Test suite result: 12 passed.

## Section 19 Main Figures

Status: complete PNG pass against the current experiment artifacts.

Purpose:

Generate the exact five main figures requested in Section 19 of `implementationplan.md`, using the completed Experiment 1, Experiment 2, Experiment 3, and Week 8 control outputs.

Implementation artifact:

- `src/neuromfabci/analysis/experiment1_channel_masking.py`
- `src/neuromfabci/analysis/generate_section19_figures.py`

Commands:

```powershell
python -m neuromfabci.analysis.experiment1_channel_masking --experiment-root results\experiment1_cross_session_full_e100 --output-dir results\experiment1_cross_session_full_e100\controls\channel_masking --strategies validation_epoch20_only mean_r2_early_slope_1_20_only validation_epoch20_plus_spectrum_width_change_1_20 --mask-fractions 0 0.1 0.2 0.3 --mask-repeats 5 --checkpoint-epoch 100
python -m neuromfabci.analysis.generate_section19_figures --output-dir results\section19_figures --format png
```

Output directory:

- `results/section19_figures`

Generated figures:

| Section 19 figure | File | Purpose |
| --- | --- | --- |
| Figure 1 | `figure1_project_schematic.png` | EEG trials to decoder training, checkpointed models, NIN construction, NeuroMFA spectra, and generalization analysis |
| Figure 2 | `figure2_baseline_performance.png` | Baseline performance across within-subject cross-session and LOSO settings |
| Figure 3 | `figure3_neuromfa_spectra_over_training.png` | NeuroMFA spectra over training for one good-generalizing and one poor-generalizing run |
| Figure 4 | `figure4_structural_metrics_vs_performance.png` | Structural metrics versus held-out generalization gap |
| Figure 5 | `figure5_model_selection_improvement.png` | Model-selection strategy comparison, calibration efficiency, and channel-masking robustness |

Channel-masking artifacts:

- `results/experiment1_cross_session_full_e100/controls/channel_masking/channel_masking_per_eval.csv`
- `results/experiment1_cross_session_full_e100/controls/channel_masking/channel_masking_summary.csv`
- `results/experiment1_cross_session_full_e100/controls/channel_masking/channel_masking_report.json`

Channel-masking run coverage:

- Strategies: validation-only, NeuroMFA-only, validation+NeuroMFA.
- Mask fractions: 0%, 10%, 20%, 30%.
- Mask repeats: 5 for nonzero masking fractions.
- Checkpoint epoch: 100.
- Total evaluations: 1,296.
- Subject/model/strategy groups: 81.

Manifest:

- `results/section19_figures/section19_figure_manifest.json`

Audit:

- All five PNG files were generated.
- Image dimensions were checked with PIL.
- File sizes are nonzero and plausible.
- `figure3_neuromfa_spectra_over_training.png` was opened visually and is readable/nonblank.
- `figure5_model_selection_improvement.png` was opened visually and now contains the requested channel-masking robustness panel.
- Test suite command after adding the Section 19 figure generator: `python -m pytest`
- Test suite result: 12 passed.

Scope caveats:

- Figure 2 has been regenerated after the all-subject CSP+LDA baseline, so it now includes CSP+LDA for subjects 1-9.
- Figure 5 now includes the requested channel-masking robustness panel.

## Final Non-Paper Plan Cleanup

Status: complete for the three remaining worthwhile non-paper tasks.

Purpose:

Close the remaining analysis gaps that were still worth doing before paper/report writing:

- Full all-subject CSP+LDA baseline.
- Validation-accuracy-matched pairs analysis.
- Random-initialization NeuroMFA control.

### All-Subject CSP+LDA Baseline

Implementation artifact:

- `src/neuromfabci/train/run_bnci_csp_baseline.py`

Command:

```powershell
python -m neuromfabci.train.run_bnci_csp_baseline --subjects 1 2 3 4 5 6 7 8 9 --batch-size 128 --output-dir results\bnci_csp_baseline_all_subjects
```

Output artifacts:

- `results/bnci_csp_baseline_all_subjects/subject_01_summary.json` through `subject_09_summary.json`
- `results/bnci_csp_baseline_all_subjects/tables/csp_lda_per_subject.csv`
- `results/bnci_csp_baseline_all_subjects/tables/csp_lda_summary.json`

Results:

| Subject | Test BA | Validation BA |
| ---: | ---: | ---: |
| 1 | 0.6319 | 0.6545 |
| 2 | 0.4792 | 0.4918 |
| 3 | 0.7396 | 0.8537 |
| 4 | 0.5556 | 0.4191 |
| 5 | 0.3542 | 0.2441 |
| 6 | 0.4306 | 0.3933 |
| 7 | 0.5521 | 0.6570 |
| 8 | 0.7153 | 0.8162 |
| 9 | 0.7083 | 0.6197 |

Aggregate:

- Subjects: 9 / 9.
- Mean test balanced accuracy: 0.5741.
- Figure 2 was regenerated after this run, so the Section 19 baseline-performance figure now includes subject-wise CSP+LDA for all BNCI subjects.

### Validation-Accuracy-Matched Pairs

Implementation artifact:

- `src/neuromfabci/analysis/experiment1_validation_matched_pairs.py`

Command:

```powershell
python -m neuromfabci.analysis.experiment1_validation_matched_pairs results\experiment1_cross_session_full_e100 --output-dir results\experiment1_cross_session_full_e100\validation_matched_pairs --tolerances 0.005 0.01 0.02 --match-scope subject_model
```

Output artifacts:

- `results/experiment1_cross_session_full_e100/validation_matched_pairs/experiment1_validation_matched_pairs.csv`
- `results/experiment1_cross_session_full_e100/validation_matched_pairs/experiment1_validation_matched_pair_summary.csv`
- `results/experiment1_cross_session_full_e100/validation_matched_pairs/experiment1_validation_matched_pair_report.json`

Coverage:

- Match scope: within subject/model groups.
- Tolerances: 0.005, 0.010, 0.020 validation balanced accuracy.
- Total matched pairs: 97.

Key result:

The validation-matched analysis does not rescue final static NeuroMFA as a clean positive predictor. At the widest tolerance, final spectrum width is negatively associated with the size of the matched-pair test-performance gap:

- Tolerance: 0.020.
- Feature: final spectrum width.
- Pairs: 59.
- Spearman r with absolute test gap: -0.3591.
- p-value: 0.00522.
- Better-test run had higher final spectrum width in only 42.4% of pairs.

The more plausible positive signal remains early training dynamics:

- Tolerance: 0.020.
- Feature: early mean-R2 slope over epochs 1-20.
- Pairs: 59.
- Spearman r with absolute test gap: 0.3177.
- p-value: 0.0142.
- Better-test run had higher early mean-R2 slope in 62.7% of pairs.

Interpretation:

This strengthens the existing claim discipline. When validation accuracy is held nearly constant inside subject/model groups, final static weight-NeuroMFA is not a reliable discriminator of the better generalizer. The best remaining signal is still a training-dynamics feature, not a final spectrum value.

### Random-Initialization NeuroMFA Control

Implementation artifact:

- `src/neuromfabci/analysis/experiment1_random_initialization_control.py`

Command:

```powershell
python -m neuromfabci.analysis.experiment1_random_initialization_control results\experiment1_cross_session_full_e100 --output-dir results\experiment1_cross_session_full_e100\controls\random_initialization
```

Output artifacts:

- `results/experiment1_cross_session_full_e100/controls/random_initialization/experiment1_random_initialization_metrics.csv`
- `results/experiment1_cross_session_full_e100/controls/random_initialization/experiment1_random_initialization_features.csv`
- `results/experiment1_cross_session_full_e100/controls/random_initialization/experiment1_random_initialization_by_model.csv`
- `results/experiment1_cross_session_full_e100/controls/random_initialization/experiment1_random_initialization_correlations.csv`
- `results/experiment1_cross_session_full_e100/controls/random_initialization/experiment1_random_initialization_report.json`

Coverage:

- Runs: 135.
- Subjects: 1-9.
- Models: EEGNet, ShallowConvNet, Deep4Net.
- Seeds: 1-5.

Model-level trained-vs-random summary:

| Model | Runs | Trained width | Random width | Trained - random width | Trained alpha peak | Random alpha peak | Trained - random alpha peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Deep4Net | 45 | 2.2368 | 2.0953 | 0.1416 | 2.5438 | 2.4366 | 0.1071 |
| EEGNet | 45 | 4.4264 | 4.9039 | -0.4776 | 3.5973 | 4.0762 | -0.4789 |
| ShallowConvNet | 45 | 5.0668 | 4.5326 | 0.5342 | 5.1140 | 4.6491 | 0.4648 |

Key result:

Random-initialization NeuroMFA already carries a strong pooled relationship with test performance:

- Predictor: random alpha peak.
- Scope: overall.
- n: 135.
- Spearman r: 0.4496.
- p-value: 4.50e-08.

The strongest trained-minus-random signal is model-specific:

- Predictor: trained-minus-random alpha peak.
- Scope: Deep4Net.
- n: 45.
- Spearman r: 0.4792.
- p-value: 0.000867.

Interpretation:

This is an important negative/control result. Pooled final NeuroMFA-performance correlations are partly architecture-prior correlations because randomly initialized models already show similar pooled structure/performance associations. The defensible interpretation is not that final weight-NeuroMFA generally predicts BCI generalization. The defensible interpretation is narrower:

- Training changes NeuroMFA structure in architecture-specific ways.
- ShallowConvNet and Deep4Net show trained-vs-random structural shifts.
- Deep4Net retains the clearest model-specific trained-minus-random relationship.
- The strongest practical result remains dynamics-based, not final static weight spectra.

Verification:

- Section 19 figures regenerated after the all-subject CSP baseline.
- `figure2_baseline_performance.png` dimensions after regeneration: 2617 x 1735.
- Test suite command after all three tasks: `python -m pytest`
- Test suite result: 12 passed.

## Discussion Note: Value of the Structural Differences

The implementation results are not a clean positive result for the original strongest hypothesis. NeuroMFA metrics are not yet valuable as standalone predictive biomarkers of BCI decoder generalization. The controls make that clear: validation accuracy remains much stronger, final static weight-NeuroMFA is architecture-confounded, calibration prediction is weak, and label-shuffled/random-initialized models can still produce plausible NeuroMFA structure.

However, the structural differences are still useful and should be discussed in the report. The best framing is:

> NeuroMFA metrics were more successful as descriptive structural probes than as standalone predictors of held-out BCI performance.

This is a defensible methodological finding. The metrics expose architecture priors, quantify how training moves a model away from those priors, and reveal when apparent performance correlations are probably confounded.

Concrete interpretation:

- ShallowConvNet showed clear trained-vs-random and trained-vs-shuffled structural shifts. This suggests its learned filter organization becomes measurably different from architecture priors.
- EEGNet behaved differently: training reduced some final spectrum metrics relative to random initialization. This suggests compact/depthwise EEG architectures may impose strong structural constraints before task learning even starts.
- Deep4Net had the clearest model-specific trained-minus-random relationship with performance, suggesting richer architectures may leave more room for meaningful NeuroMFA variation.
- Label-shuffle controls showed that some final metrics survive meaningless training. This is not simply a failure of NeuroMFA; it is a warning that final weight structure measures architecture and optimization as much as task learning.

The value of these metrics is therefore not:

- "NeuroMFA predicts success."

The value is:

- They expose architecture priors.
- They quantify trained-vs-random and trained-vs-shuffled structural movement.
- They identify when pooled structure-performance correlations are likely confounded.
- They help decide which graph definitions, architectures, and training phases are worth deeper analysis.

If there were a next experiment, it should not be more of the same raw final-metric analysis. The sharper next question would be:

> Does meaningful BCI learning change trained-minus-random or trained-minus-shuffled NeuroMFA trajectories differently than meaningless optimization or architecture priors?

For the report, this should become its own discussion subsection:

**NeuroMFA as a structural diagnostic rather than a performance predictor.**

That framing turns the mixed predictive result into a coherent contribution: NeuroMFA is useful for characterizing internal decoder structure and exposing confounds, even though raw final weight spectra are not reliable standalone predictors of BCI generalization in this setting.

## Final Pre-Writeup Polish

Status: complete.

Purpose:

Complete the final bounded analysis pass before writing:

- Clarify the Graph A vs Graph B issue.
- Put uncertainty around the small NeuroMFA-assisted model-selection gain.
- Synthesize trained-minus-control evidence into the diagnostic framing.

### Graph A vs Graph B Ablation

Implementation artifact:

- `src/neuromfabci/analysis/experiment1_graph_ablation.py`

Command:

```powershell
python -m neuromfabci.analysis.experiment1_graph_ablation results\experiment1_cross_session_full_e100 --output-dir results\experiment1_cross_session_full_e100\graph_ablation
```

Output artifacts:

- `results/experiment1_cross_session_full_e100/graph_ablation/experiment1_graph_ablation_per_run.csv`
- `results/experiment1_cross_session_full_e100/graph_ablation/experiment1_graph_ablation_by_model.csv`
- `results/experiment1_cross_session_full_e100/graph_ablation/experiment1_graph_ablation_correlations.csv`
- `results/experiment1_cross_session_full_e100/graph_ablation/experiment1_graph_ablation_report.json`

Coverage:

- Experiment 1 final checkpoints: 135 / 135.
- Graph A: filter-only weight NIN, `include_inputs=False`.
- Graph B: EEG-input-augmented weight NIN, `include_inputs=True`.

Model-level summary:

| Model | Runs | Graph A width | Graph B width | B - A width | Graph A alpha peak | Graph B alpha peak | B - A alpha peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Deep4Net | 45 | 2.4291 | 2.2368 | -0.1922 | 2.5612 | 2.5438 | -0.0174 |
| EEGNet | 45 | 5.0586 | 4.4264 | -0.6322 | 2.5670 | 3.5973 | 1.0303 |
| ShallowConvNet | 45 | 5.2147 | 5.0668 | -0.1479 | 5.1885 | 5.1140 | -0.0745 |

Top correlations:

| Graph | Scope | Metric | Spearman r | p-value |
| --- | --- | --- | ---: | ---: |
| Graph A filter-only | ShallowConvNet | mean R2 | -0.5087 | 0.000360 |
| Graph B input-augmented | Deep4Net | alpha peak | 0.4905 | 0.000625 |
| Graph B - Graph A | ShallowConvNet | mean R2 | 0.4044 | 0.00587 |

Interpretation:

Graph A and Graph B are not interchangeable. Adding EEG input nodes changes the metrics most strongly for EEGNet, especially alpha peak, which supports being explicit in the report that the main Experiment 1 weight analyses used the EEG-input-augmented graph. The ablation does not overturn the main story; it sharpens it. Graph definition matters, and input augmentation is part of the structural object being measured.

### Seed-Selection Bootstrap

Implementation artifact:

- `src/neuromfabci/analysis/experiment1_seed_selection_bootstrap.py`

Command:

```powershell
python -m neuromfabci.analysis.experiment1_seed_selection_bootstrap results\experiment1_cross_session_full_e100 --output-dir results\experiment1_cross_session_full_e100\dynamics\seed_selection_bootstrap --n-bootstrap 10000
```

Output artifacts:

- `results/experiment1_cross_session_full_e100/dynamics/seed_selection_bootstrap/experiment1_seed_selection_wide.csv`
- `results/experiment1_cross_session_full_e100/dynamics/seed_selection_bootstrap/experiment1_seed_selection_strategy_summary.csv`
- `results/experiment1_cross_session_full_e100/dynamics/seed_selection_bootstrap/experiment1_seed_selection_bootstrap_samples.csv`
- `results/experiment1_cross_session_full_e100/dynamics/seed_selection_bootstrap/experiment1_seed_selection_bootstrap_pairwise.csv`
- `results/experiment1_cross_session_full_e100/dynamics/seed_selection_bootstrap/experiment1_seed_selection_bootstrap_report.json`

Coverage:

- Groups: 27 subject/model groups.
- Bootstrap draws: 10,000.
- Baseline: epoch-20 validation balanced accuracy selection.

Primary comparison:

| Strategy | Mean selected test BA | Mean difference vs validation-only | 95% bootstrap CI | Bootstrap P(diff > 0) | Fraction groups above validation-only |
| --- | ---: | ---: | --- | ---: | ---: |
| Validation + spectrum-width change | 0.5123 | 0.00784 | [-0.00399, 0.01981] | 0.9044 | 0.3333 |
| Validation + mean-R2 early slope | 0.5095 | 0.00502 | [-0.01273, 0.02392] | 0.7027 | 0.3333 |
| Lowest validation loss | 0.5076 | 0.00309 | [-0.01222, 0.01955] | 0.6428 | 0.2963 |
| Mean-R2 early slope only | 0.5072 | 0.00270 | [-0.01492, 0.02006] | 0.6148 | 0.3704 |

Interpretation:

The model-selection result is suggestive, not decisive. Validation plus NeuroMFA dynamics has the best mean selected test performance and is positive in about 90% of bootstrap resamples, but the 95% bootstrap interval crosses zero and only one third of individual subject/model groups improve over validation-only. The correct report language is:

> NeuroMFA dynamics produced a small, uncertain model-selection improvement over validation-only selection.

Not:

> NeuroMFA reliably improves model selection.

### Trained-Minus-Control Synthesis

Implementation artifact:

- `src/neuromfabci/analysis/control_synthesis.py`

Command:

```powershell
python -m neuromfabci.analysis.control_synthesis --experiment-root results\experiment1_cross_session_full_e100 --label-shuffle-root results\controls\label_shuffle_seed1_e20 --output-dir results\control_synthesis
```

Output artifacts:

- `results/control_synthesis/trained_minus_control_synthesis_by_model.csv`
- `results/control_synthesis/trained_minus_control_synthesis_summary.csv`
- `results/control_synthesis/trained_minus_control_synthesis.md`
- `results/control_synthesis/trained_minus_control_synthesis_report.json`

Coverage:

- Control types: random initialization, shuffled weights, label shuffle.
- Models: EEGNet, ShallowConvNet, Deep4Net.
- Metrics: spectrum width, alpha peak, mean R2.
- Rows: 27 model/control/metric rows.

Interpretation:

The synthesis table makes the final framing cleaner:

- Random initialization tests movement away from architecture priors.
- Shuffled weights test organization beyond layer-wise weight-value distributions.
- Label shuffle tests task-label specificity at matched epoch count.

The results support the diagnostic framing:

- ShallowConvNet has large trained-minus-random and trained-minus-shuffled structural shifts, especially spectrum width and alpha peak.
- EEGNet has strong architecture-prior behavior and training often reduces width/alpha peak relative to random initialization.
- Deep4Net has smaller trained-minus-control shifts but retains the clearest model-specific trained-minus-random performance relationship from the earlier random-init control.
- Label-shuffle differences are very small across all three models at epoch 20, reinforcing that raw final or mid-training weight spectra are not strongly task-label-specific.

Final pre-writeup conclusion:

Raw final weight-NeuroMFA should not be presented as a standalone performance predictor. The report should organize NeuroMFA evidence into three categories:

| Metric type | Meaning | Status |
| --- | --- | --- |
| Raw final NeuroMFA | Architecture plus training endpoint | Confounded |
| Early NeuroMFA dynamics | Structural evolution during learning | Modestly positive but uncertain |
| Trained-minus-control NeuroMFA | Movement away from priors or failure controls | Most conceptually defensible |

Verification:

- Graph ablation report exists and covers 135 Experiment 1 final checkpoints.
- Seed-selection bootstrap report exists and covers 27 subject/model groups with 10,000 bootstrap draws.
- Control synthesis report exists and covers 27 model/control/metric rows.
- Test suite command after all final pre-writeup polish analyses: `python -m pytest`
- Test suite result: 12 passed.
