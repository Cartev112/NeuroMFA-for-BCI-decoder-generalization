# NeuroMFA BCI

This repository stress-tests NeuroMFA-style structural analysis on EEG motor-imagery BCI decoders.

The original question was whether multifractal structure inside trained EEG decoders could predict cross-session or cross-subject generalization. The final result is more nuanced:

> NeuroMFA is useful as a structural diagnostic for EEG decoders, but raw final weight-graph NeuroMFA metrics are not reliable standalone predictors of BCI generalization.

The project adapts NeuroMFA to PyTorch EEG decoders by building neuron-interaction networks (NINs), computing multifractal spectra over graph neighborhoods, and comparing structural metrics against held-out decoding performance, calibration behavior, robustness tests, and controls.

## Main Findings

- The full BNCI2014_001 pipeline works: data loading, preprocessing, CSP+LDA baseline, neural training, checkpointing, graph extraction, NeuroMFA metrics, controls, and figures are all implemented.
- CSP+LDA is a credible sanity baseline across all 9 subjects, with mean test balanced accuracy around `0.574`.
- ShallowConvNet is the strongest within-subject neural baseline in the completed Experiment 1 grid.
- Pooled final weight-NeuroMFA metrics correlate with performance, but controls show that much of this signal is architecture-confounded.
- Validation accuracy remains a much stronger predictor of held-out performance than final NeuroMFA metrics.
- Label-shuffled and random-initialization controls show that plausible NeuroMFA spectra can appear even when task learning is absent or before training.
- Early NeuroMFA dynamics are more promising than final static spectra, but their model-selection benefit is small and uncertain.
- Activation-NeuroMFA is structurally distinct from weight-NeuroMFA, but it does not currently give a clear predictive improvement.
- Calibration improves target-subject performance, but source NeuroMFA only weakly predicts calibration need.

Best current framing:

> NeuroMFA exposes architecture priors, training-induced structural movement, and confounds in EEG decoder structure. It should be treated as a diagnostic probe, not as a naive final-checkpoint performance predictor.

## Completed Experiments

### Experiment 0: Pipeline Sanity

- BNCI2014_001 subject-1 loading and preprocessing.
- CSP+LDA sanity baseline.
- EEGNet and Deep4Net neural pilots.
- Weight-based and activation-based NeuroMFA smoke tests.

### Experiment 1: Within-Subject Cross-Session

Full planned grid:

- 9 subjects.
- 3 models: EEGNet, ShallowConvNet, Deep4Net.
- 5 seeds.
- 100 epochs.
- 135 training runs.

Primary output:

- `results/experiment1_cross_session_full_e100`

Major analyses:

- Final weight-NeuroMFA correlations.
- Training-dynamics analysis.
- Activation-vs-weight NeuroMFA comparison.
- Validation-matched pairs.
- Graph A filter-only vs Graph B input-augmented ablation.
- Seed-selection bootstrap.
- Channel-masking robustness.

### Experiment 2: Leave-One-Subject-Out Transfer

- Held-out-subject transfer with EEGNet and Deep4Net.
- 9 held-out subjects x 2 models x 5 seeds = 90 runs.

Primary output:

- `results/experiment2_loso_5seed_e20`

### Experiment 3: Limited-Calibration Adaptation

- Source-subject pretraining plus target-subject calibration.
- Calibration fractions: 0%, 5%, 10%, 25%, 50%, 100%.
- 540 calibration rows.

Primary output:

- `results/experiment3_calibration_full`

Main conclusion:

- Calibration helps target-subject performance, but current source weight-NeuroMFA metrics do not robustly predict how much target-subject data a decoder needs.

## Controls

Implemented controls:

- Shuffled weights: `results/experiment1_cross_session_full_e100/controls/shuffled_weights`
- Label-shuffled training: `results/controls/label_shuffle_seed1_e20`
- Random initialization: `results/experiment1_cross_session_full_e100/controls/random_initialization`
- Validation-accuracy-matched pairs: `results/experiment1_cross_session_full_e100/validation_matched_pairs`
- Channel masking: `results/experiment1_cross_session_full_e100/controls/channel_masking`
- Graph A vs Graph B ablation: `results/experiment1_cross_session_full_e100/graph_ablation`
- Trained-minus-control synthesis: `results/control_synthesis`

The most important control result is that final static weight-NeuroMFA is not strongly task-label-specific: label-shuffled models can produce very similar epoch-20 NeuroMFA metrics, and random-initialized models already show architecture-prior structure.

## Figures

The final Section 19 figure set is in:

- `results/section19_figures`

Generated files:

- `figure1_project_schematic.png`
- `figure2_baseline_performance.png`
- `figure3_neuromfa_spectra_over_training.png`
- `figure4_structural_metrics_vs_performance.png`
- `figure5_model_selection_improvement.png`
- `section19_figure_manifest.json`

The broader diagnostic figure set is in:

- `results/week8_figures`

## Repository Layout

```text
configs/                     Dataset, model, and experiment configs
src/neuromfabci/data/         BNCI/MOABB loading and split helpers
src/neuromfabci/models/       EEG decoder construction
src/neuromfabci/train/        Training, evaluation, baselines, experiment runners
src/neuromfabci/graphs/       Weight and activation NIN extraction
src/neuromfabci/neuromfa/     Multifractal metric computation
src/neuromfabci/analysis/     Summaries, statistics, controls, figures
tests/                        Unit tests
results/                      Generated experiment outputs
```

## Setup

Install the package with EEG dependencies:

```powershell
python -m pip install -e ".[eeg,dev]"
```

Run the test suite:

```powershell
python -m pytest
```

Current verified status:

- `12 passed`

## Useful Commands

Run the toy smoke test:

```powershell
python -m neuromfabci.train.run_toy
```

Run the all-subject CSP+LDA baseline:

```powershell
python -m neuromfabci.train.run_bnci_csp_baseline --subjects 1 2 3 4 5 6 7 8 9 --batch-size 128 --output-dir results\bnci_csp_baseline_all_subjects
```

Run Experiment 1:

```powershell
python -m neuromfabci.train.run_experiment1_cross_session --subjects 1 2 3 4 5 6 7 8 9 --models eegnet shallowconvnet deep4net --seeds 1 2 3 4 5 --epochs 100 --batch-size 64 --output-dir results\experiment1_cross_session_full_e100 --skip-existing
```

Summarize and analyze Experiment 1:

```powershell
python -m neuromfabci.analysis.summarize_experiment1 results\experiment1_cross_session_full_e100
python -m neuromfabci.analysis.experiment1_statistics results\experiment1_cross_session_full_e100 --output-dir results\experiment1_cross_session_full_e100\statistics
python -m neuromfabci.analysis.experiment1_dynamics results\experiment1_cross_session_full_e100 --output-dir results\experiment1_cross_session_full_e100\dynamics
```

Run final pre-writeup analyses:

```powershell
python -m neuromfabci.analysis.experiment1_graph_ablation results\experiment1_cross_session_full_e100 --output-dir results\experiment1_cross_session_full_e100\graph_ablation
python -m neuromfabci.analysis.experiment1_seed_selection_bootstrap results\experiment1_cross_session_full_e100 --output-dir results\experiment1_cross_session_full_e100\dynamics\seed_selection_bootstrap --n-bootstrap 10000
python -m neuromfabci.analysis.control_synthesis --experiment-root results\experiment1_cross_session_full_e100 --label-shuffle-root results\controls\label_shuffle_seed1_e20 --output-dir results\control_synthesis
```

Generate the final figure set:

```powershell
python -m neuromfabci.analysis.generate_section19_figures --output-dir results\section19_figures --format png
```

## Interpretation for Writeup

The report should avoid claiming that NeuroMFA predicts BCI generalization in a broad sense. The strongest defensible conclusion is:

- Raw final NeuroMFA is architecture-sensitive and confounded.
- Early NeuroMFA dynamics show modest, uncertain predictive value.
- Trained-minus-control NeuroMFA is the most conceptually defensible structural quantity.
- NeuroMFA is useful for diagnosing decoder structure, architecture priors, and learning-induced movement, not for replacing validation performance as a model-selection criterion.

Suggested report subsection title:

**NeuroMFA as a structural diagnostic rather than a performance predictor.**

