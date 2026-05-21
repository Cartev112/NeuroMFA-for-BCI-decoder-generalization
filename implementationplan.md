# Implementation Plan: NeuroMFA for BCI decoder generalization

## Working Title

Neuron-based multifractal analysis of neural-signal decoders: predicting cross-subject and cross-session BCI generalization from internal model structure

## Central Idea

Train EEG motor-imagery decoders, convert their internal learned structure into neuron-interaction networks, compute NeuroMFA-style multifractal metrics over training, and test whether those metrics predict cross-subject or cross-session generalization.

NeuroMFA is especially relevant because the method represents neural networks as Neuron Interaction Networks, then uses multifractal analysis to quantify regularity, heterogeneity, and structural evolution in the model's internal organization. The motivation is to move beyond black-box performance and connect internal structure to model capability.

## 1. Main research question

### Primary Question

Can NeuroMFA-style structural metrics predict whether an EEG-based BCI decoder will generalize across subjects and sessions?

More concretely:

Given two trained EEG decoders with similar training accuracy, can their internal neuron-interaction structures help explain why one generalizes better to unseen subjects or sessions?

### Secondary Questions

- Do successful BCI decoders show a characteristic evolution of heterogeneity and regularity during training?
- Are NeuroMFA metrics predictive beyond ordinary quantities like training loss, validation accuracy, parameter count, weight norm, or model confidence?
- Are weight-based neuron-interaction networks sufficient, or do activation-based interaction networks better capture BCI-relevant generalization?
- Can NeuroMFA metrics be used for practical model selection, early stopping, or detecting likely decoder failure?

## 2. Core hypothesis

The working hypothesis should be:

BCI decoders that generalize well develop internal interaction networks with more organized multiscale structure than decoders that overfit to one subject or session.

In NeuroMFA language, the prediction is that heterogeneity and regularity/irregularity metrics will evolve differently in robust decoders than in brittle decoders. The NeuroMFA paper defines the multifractal spectrum width as a heterogeneity measure and uses the spectrum peak location as a regularity/irregularity-related metric, then combines these ideas to quantify structural evolution during training.

For this project, I would not initially claim that these metrics measure “emergence” in BCI decoders. That would be too strong. I would frame them as:

structural predictors of generalization and robustness.

That is safer and more scientifically defensible.

## 3. Minimal viable project

The smallest version that is still interesting:

- Use BCI Competition IV Dataset 2a / BNCI2014_001.
- Train EEGNet, ShallowConvNet, and Deep4Net-style decoders.
- Evaluate within-subject cross-session and leave-one-subject-out performance.
- Save checkpoints throughout training.
- Build neuron-interaction networks from each checkpoint.
- Compute NeuroMFA-style metrics.
- Test whether those metrics predict final held-out performance and generalization gap.

BNCI2014_001 is a strong primary dataset because it is a standard four-class motor-imagery benchmark with 9 subjects, 22 EEG channels, 4 classes, 2 sessions, and 4-second trials. MOABB’s documentation explicitly identifies it as the dataset commonly known as BCI Competition IV Dataset 2a and notes its usefulness for transfer learning and cross-session variability analysis.

## 4. Recommended datasets

### Dataset A: BNCI2014_001 / BCI Competition IV 2a

Use this as the main dataset.

Why:

- Standard motor-imagery benchmark.
- Manageable size.
- Same channel layout across subjects.
- Good for cross-session and cross-subject testing.
- Available through MOABB and Braindecode.

MOABB reports BNCI2014_001 as having 9 subjects, 22 EEG channels, 4 classes, 144 trials per class, 4-second trials, 250 Hz sampling, and 2 sessions.

- Primary split

For each subject:

- Train: session 0train
- Validation: held-out portion of session 0train
- Test: session 1test

This answers:

Does the decoder trained on one session generalize to the same subject on a later session?

- Secondary split

Leave-one-subject-out:

- Train: 8 subjects
- Validation: subset of training subjects
- Test: held-out subject

This answers:

Does the decoder generalize to a new person?

- Calibration split

For each held-out subject:

- Train base model on other subjects.
- Fine-tune using 0%, 5%, 10%, 25%, 50%, and 100% of that subject's training-session data.
- Test on that subject's test-session data.

This answers:

Do NeuroMFA metrics predict how much calibration a decoder needs?

### Dataset B: PhysioNet EEG Motor Movement/Imagery Dataset

Use this as the scale-up / replication dataset, not the first dataset.

PhysioNet’s EEG Motor Movement/Imagery Dataset contains 64-channel EEG recordings from subjects performing real and imagined motor tasks using the BCI2000 system. The dataset includes 14 runs per subject, including baseline eyes-open/eyes-closed runs and real or imagined fist/feet movement tasks; signals are sampled at 160 Hz and distributed in EDF+ format with annotation channels.

### Why use it second

Much larger subject count.
Useful for testing whether any NeuroMFA-generalization relationship survives beyond the small BNCI dataset.
But the task design is less directly comparable to BNCI2014_001, so it is better as replication.
PhysioNet task setup

Start simple:

Use imagined left fist vs imagined right fist.
Use runs 4, 8, and 12.
Labels:
- T1 = left fist imagery
T2 = right fist imagery
T0 = rest, either excluded or used in a three-class variant.

The PhysioNet documentation maps T0 to rest, T1 to left fist or both fists depending on run type, and T2 to right fist or both feet depending on run type.

## 5. Software stack

Use a standard, reproducible Python EEG/ML stack.

### Core Tools

PyTorch for model training.
Braindecode for EEG deep-learning models and preprocessing.
MOABB for standardized BCI dataset access and benchmark splits.
MNE for EEG preprocessing.
scikit-learn for classical baselines and statistical models.
NetworkX / SciPy sparse for graph analysis.
NumPy / pandas for data handling.
Matplotlib for plots.

Braindecode is currently described as an open-source Python toolbox for decoding raw electrophysiological brain data with deep-learning models, with dataset fetchers, preprocessing tools, visualization tools, model implementations, and augmentations for EEG, ECoG, and MEG. Braindecode also provides examples showing how to fetch BNCI2014_001 through MOABB and preprocess it for model training.

## 6. Baseline models

Use three model families.

### Model 1: EEGNet

Use EEGNet as the compact, BCI-standard neural baseline.

EEGNet is a compact convolutional network designed for EEG-based BCIs. The paper introduced depthwise and separable convolutions for EEG-specific feature extraction and evaluated the architecture across several BCI paradigms, including sensory motor rhythms.

### Why include it

It is recognizable to BCI people.
It is lightweight.
It is easy to train.
Its compactness makes it a useful stress test: can NeuroMFA work on small decoders?

### Potential issue

It may be too small for stable multifractal analysis. Use it, but do not rely on it alone.
### Model 2: ShallowConvNet / ShallowFBCSPNet

Use this as the interpretable motor-imagery ConvNet baseline.

### Why include it

It is designed around EEG frequency-band/spatial-filter logic.
It provides a bridge between classical CSP-style decoding and deep learning.
It has a simple enough architecture that graph construction is tractable.
### Model 3: Deep4Net / DeepConvNet

Use this as the richer architecture for NeuroMFA.

Deep ConvNet and Shallow ConvNet were introduced in the EEG decoding literature to decode task-related information from raw EEG with convolutional neural networks and to support visualization/interpretability of learned EEG features.

### Why include it

It has more layers and more filters than EEGNet.
It should give NeuroMFA more internal structure to analyze.
If NeuroMFA works better here than in EEGNet, that itself is informative.
### Optional Model 4: EEG-Conformer or small Transformer

Only add this after the CNN pipeline works.

Why:

It connects to your AI architecture interests.
It creates a bridge to transformer/foundation-model EEG work.
But the graph construction is more complex because attention heads, MLP neurons, token embeddings, and channel/time patches all create multiple possible definitions of “neuron.”

I would not start here.

## 7. Classical sanity baseline

Include one non-neural baseline:

- CSP + LDA

This will not be used for NeuroMFA, but it gives a sanity check that the preprocessing and labels are correct. MOABB’s motor-imagery tutorial uses BCI Competition IV 2a with CSP to enhance EEG signal-to-noise ratio and LDA for classification, which makes it a natural benchmark sanity check.

The project should never reach the NeuroMFA stage until CSP/LDA and at least one neural model produce sensible above-chance performance.

## 8. Preprocessing plan

- BNCI2014_001 preprocessing

Use a conservative pipeline:

Load data through MOABB or Braindecode’s MOABB interface.
Pick EEG channels only.
Resample to 100 Hz or 128 Hz for computational efficiency.
Bandpass filter around 4–38 Hz or 4–40 Hz.
Epoch trials into fixed 4-second windows.
Standardize each channel using training-set statistics only.
Split into train, validation, and test without leakage.
Cache preprocessed tensors and metadata.

Braindecode’s MOABB example explicitly shows BNCI2014_001 being fetched through MOABBDataset, EEG channels being picked, and resampling to 100 Hz as part of a typical preprocessing workflow.

- Avoid leakage

This is crucial.

Normalization, standardization, augmentation statistics, and hyperparameter selection must be fit only on training data. The test session or held-out subject must remain untouched until final evaluation.

For cross-subject experiments, standardization should be handled carefully:

Option A: normalize each subject independently using only that subject’s training/calibration data.
Option B: normalize using source-subject training statistics, then test on target.
Option C: compare both as an ablation.

For the initial project, use Option A for within-subject cross-session and Option B or limited-calibration normalization for leave-one-subject-out.

## 9. Training protocol

### Basic Training Settings

Use the same training protocol across models unless a model clearly needs a different learning rate.

### Suggested defaults

- Loss: cross-entropy
- Optimizer: AdamW
- Learning rate: 1e-3
- Weight decay: 1e-4
- Batch size: 32 or 64
- Epochs: 100
- Early stopping patience: 20 epochs
- Validation metric: balanced accuracy
- Seeds: at least 5 per condition
Checkpoint frequency: every epoch for the first 20 epochs, then every 5 epochs

Save every checkpoint needed for structural analysis, not just the best model.

### What to Save Per Checkpoint

For every run and checkpoint:

- Model state dict
- Training loss
- Validation loss
- Training accuracy
- Validation accuracy
- Balanced accuracy
- Cohen’s kappa
- Macro F1
- Confusion matrix
- Weight norms
- Gradient norms, if available
- Prediction entropy / confidence
- NeuroMFA metrics
- Random seed
- Dataset split metadata
- Subject/session IDs
Hyperparameters

The key is that every checkpoint becomes a data point in the later analysis.

## 10. Experimental design

### Experiment 0: pipeline sanity check

Goal:

Verify that data loading, preprocessing, model training, and evaluation work.

### Use

- BNCI2014_001
- One subject
- CSP + LDA
- EEGNet
- One seed
- Train on session 0train
Test on session 1test

### Success criterion

Labels are correct.
Models train without bugs.
Performance is above chance for at least some subjects.
Confusion matrices are plausible.
### Experiment 1: within-subject cross-session generalization

Goal:

Determine whether NeuroMFA metrics predict session-to-session generalization.

Design:

For each subject in BNCI2014_001:

Train on session 0train.
Validate on held-out portion of session 0train.
Test on session 1test.

### Models

- EEGNet
- ShallowConvNet
Deep4Net

### Seeds

5 seeds per subject/model.

### Total runs

9 subjects × 3 models × 5 seeds = 135 training runs.

This sounds like a lot, but the models are small. If compute is limited, start with 3 seeds and add more later.

### Primary target variable

Final test balanced accuracy.

### Secondary target variables

Generalization gap = validation balanced accuracy − test balanced accuracy.
Test Cohen’s kappa.
Best-checkpoint vs final-checkpoint difference.
Calibration-free robustness.

### Main analysis

Do NeuroMFA metrics at early or middle checkpoints predict final test performance?

### Experiment 2: leave-one-subject-out generalization

Goal:

Test whether NeuroMFA metrics relate to cross-subject transfer.

Design:

For each held-out subject:

Train on 8 subjects.
Validate on a source-subject validation subset.
Test on the held-out subject.

### Models

Start with Deep4Net and EEGNet.
Add ShallowConvNet if time permits.

### Seeds

5 seeds.

### Total runs

9 held-out subjects × 2 models × 5 seeds = 90 runs.

### Primary target

Held-out-subject balanced accuracy.

### Secondary target

Target-subject calibration efficiency.

This experiment is more important conceptually than Experiment 1, but Experiment 1 is easier to debug.

### Experiment 3: limited-calibration adaptation

Goal:

Test whether NeuroMFA metrics predict how much target-subject data a decoder needs.

Design:

For each held-out subject:

Pretrain on other subjects.
Fine-tune with:
- 0% target data
- 5% target data
- 10% target data
- 25% target data
- 50% target data
100% target training data
Test on held-out target session.

Targets:

Accuracy after k calibration trials.
Area under the calibration curve.
Number of calibration trials needed to reach a threshold.

This aligns with the broader BCI robustness problem. The FALCON benchmark for intracortical BCI frames real-world neural decoding around cross-day nonstationarity, few-shot adaptation, and minimizing recalibration burden.

### Experiment 4: PhysioNet replication

Goal:

Test whether the findings replicate on a larger EEG motor-imagery dataset.

Do this only after BNCI results are stable.

### Suggested first PhysioNet task

Imagined left fist vs imagined right fist.
Use runs 4, 8, and 12.
Binary classification.
Leave-one-subject-out or group-based split.

### Why this matters

BNCI2014_001 has only 9 subjects. If a NeuroMFA signal appears there, it could be idiosyncratic. PhysioNet gives a larger testbed with 64-channel EEG and many subjects.

## 11. The key technical piece: adapting NeuroMFA to EEG decoders

This is the heart of the project.

NeuroMFA was developed for large neural models by turning the network into a Neuron Interaction Network, where nodes are neurons and directed weighted edges represent learned interactions between neurons in adjacent layers. The method then uses shortest-path neighborhoods and box-growing multifractal analysis to quantify multiscale structure.

- For EEG ConvNets, you need to define what counts as a “neuron.”

### Graph Definitions

I would implement three versions and compare them.

### Graph A: filter-level weight NIN

This should be the main graph.

#### Nodes

Each node is a learned feature channel/filter in a hidden layer.

For example, in a ConvNet:

Temporal convolution filters are nodes.
Spatial convolution filters are nodes.
Separable/depthwise filters are nodes.
Dense-layer hidden units are nodes, if present.
Classification logits can be included or excluded; I would exclude them in the main analysis and include them in an ablation.
#### Edges

Edges connect feature channels in layer l to feature channels in layer l+1.

For a convolutional layer with weights:

```text
W in R^{C_out x C_in x k_t x k_s}
```

define the interaction strength from input channel `i` to output channel `j` as:

```text
s_{i->j} = (1 / (k_t k_s)) * sum_{a,b} |W_{j,i,a,b}|
```

For a linear layer:

```text
s_{i->j} = |W_{j,i}|
```

Then convert strength to distance:

```text
d_{i->j} = 1 / (s_{i->j} + epsilon)
```

Because NeuroMFA uses stronger interactions as shorter graph distances, this inverse-distance transform matches the basic logic of the original method. The NeuroMFA paper notes the need to transform neural-network weights into non-negative edge quantities and define shortest-path distances for neuron interaction analysis.

#### Normalization

Normalize strengths layer-wise before converting to distances:

```text
s_tilde_{i->j} = s_{i->j} / (median(s_l) + epsilon)
d_{i->j} = 1 / (s_tilde_{i->j} + epsilon)
```

This prevents one layer's raw weight scale from dominating the entire graph.

### Graph B: input-augmented weight NIN

This graph includes EEG electrodes as input nodes.

#### Nodes

EEG channels/electrodes.
Hidden feature channels.
Optional output logits.
#### Edges

Edges from electrodes to first-layer filters are computed from the first spatial/temporal convolutional weights. This is useful because EEG decoding depends heavily on spatial filters, electrode geometry, and learned channel combinations.

Why include this:

It lets you ask whether robust decoders develop different input-to-feature interaction structure.

### Potential issue

Electrode nodes are not artificial neurons, so this is less faithful to NeuroMFA. Use it as an ablation, not the primary graph.

### Graph C: activation-based NIN

This may be the most BCI-relevant graph.

#### Nodes

Same as Graph A: hidden feature channels or units.

#### Edges

Instead of using learned weights only, define interaction strength from activations.

For a batch of validation EEG trials, collect activations:

```text
A_l in R^{N x C_l x T_l}
```

Compress each channel activation into a vector:

```text
z_{l,i} = flatten(A_l[:, i, :])
```

Then define interaction strength between channel `i` in layer `l` and channel `j` in layer `l + 1` as one of:

```text
s_{i->j} = |corr(z_{l,i}, z_{l+1,j})|
```

or:

```text
s_{i->j} = E[partial z_{l+1,j} / partial z_{l,i}]
```

Start with correlation because it is easier.

Why activation-based graphs matter:

Weight graphs are architecture-intrinsic.
Activation graphs are data-conditioned.
BCI generalization may depend more on how the model organizes subject-specific neural data than on raw weights alone.

### Main comparison

Does activation-NeuroMFA predict held-out performance better than weight-NeuroMFA?

That is an excellent research question.

## 12. Multifractal computation

For each graph and checkpoint:

### Step 1: Build the Weighted Graph

Create graph `G = (V, E, d)`, where:

- `V` = nodes / neurons / filters
- `E` = directed edges
- `d` = non-negative edge distance

For the main analysis, use the directed graph. For stability, also compute a symmetrized version as a control.

### Step 2: Compute Shortest-Path Neighborhoods

For each sampled node `v`, compute shortest-path distances `D(v, u)` to reachable nodes `u`.

NeuroMFA uses shortest-path neighborhoods to define which neurons are close to a given neuron under the interaction graph.

For small ConvNets, use all nodes if possible. For larger models, sample nodes per layer and repeat sampling.

### Suggested Defaults

- If fewer than 1,000 total nodes: use all nodes.
- If more than 1,000 nodes: sample 64 nodes per layer.
- Repeat random sampling 10 times.
- Report mean and standard deviation across samples.

The original NeuroMFA paper uses sampled neuron interaction networks for efficiency and reports averaging over multiple sampled networks.

### Step 3: Define Radii

For each graph, define radius values using quantiles of shortest-path distances:

```text
r in {q10, q20, ..., q90}
```

This is more stable than using raw equally spaced radii because distance scales will vary across models and checkpoints.

### Step 4: Compute Mass Around Each Node

For each node `v` and radius `r`:

```text
m_v(r) = |{u : D(v, u) <= r}|
p_v(r) = m_v(r) / |V|
```

This captures how much graph mass is reachable around a node at a given scale.

### Step 5: Compute the Partition Function

For each distortion factor `q`:

```text
Z(q, r) = sum_{v in V} p_v(r)^q
```

Use:

```text
q in {-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5}
```

In practice, handle `q = 1` carefully because multifractal formalisms often require special treatment around `q = 1`. A simple implementation can compute it with small epsilon stabilization and later add the formal correction.

The NeuroMFA method uses a partition function over probability measures at different observational scales and distortion factors, then estimates mass exponents from log-log scaling.

### Step 6: Estimate the Mass Exponent

For each `q`, regress:

```text
log Z(q, r) ~ tau(q) log r
```

The slope gives `tau(q)`. Store the regression `R^2`; if the log-log fit is poor, the multifractal interpretation is weak for that checkpoint/model.

### Step 7: Compute the Multifractal Spectrum

Approximate:

```text
alpha(q) = d tau(q) / dq
f(alpha) = q alpha - tau(q)
```

Use finite differences for the derivative.

The NeuroMFA paper uses the Legendre transform to compute the Lipschitz-Holder exponent and multifractal spectrum from the mass exponent.

### Step 8: Extract Metrics

For each checkpoint, compute:

#### Primary NeuroMFA Metrics

- Spectrum width: `Delta alpha = max(alpha) - min(alpha)`; interprets heterogeneity of multiscale interaction structure.
- Peak location: `alpha_peak = argmax_alpha f(alpha)`; captures the dominant singularity/regularity pattern.
- Spectrum asymmetry: `A = (alpha_peak - alpha_left) / (alpha_right - alpha_peak)`; indicates whether heterogeneity is dominated by sparse strong interactions or broader weak interactions.
- Mean log-log fit quality: average `R^2` across q-values; use this as a quality-control metric.

#### Training-Dynamics Metrics

For each metric `M_t`, compute:

- Initial value: `M_0`
- Final value: `M_T`
- Change: `M_T - M_0`
- Relative change: `(M_T - M_0) / (|M_0| + epsilon)`
- Early slope: slope over the first 10-20 epochs
- Time of stabilization
- Area under the metric curve

The most important features may not be the final spectrum but the trajectory of structural organization during training.
The most important features may not be the final spectrum but the trajectory of structural organization during training.

## 13. Prediction targets

For each training run, define targets.

- Performance targets
Final test balanced accuracy.
Best-checkpoint test balanced accuracy.
Cohen’s kappa.
Macro F1.
Calibration curve AUC.
Accuracy after limited target-subject calibration.
- Robustness targets
Generalization gap:
gap=validation accuracy−test accuracy
Drop under channel masking.
Drop under noise perturbation.
Drop from within-subject to cross-subject setting.
Failure targets

Binary target:

- failure=1

if test balanced accuracy is below a predefined threshold.

For four-class BNCI2014_001, chance is 25%, so a possible failure threshold could be:

- below 35% balanced accuracy, or
below subject-specific CSP/LDA baseline.
## 14. Statistical analysis

This is where the project becomes research rather than just visualization.

### Analysis A: correlation

For each architecture and split:

- Compute Spearman correlation between NeuroMFA metrics and test performance.
- Compute Pearson correlation as a secondary measure.
- Bootstrap confidence intervals over seeds and subjects.

Example:

```text
rho(Delta alpha_epoch20, test balanced accuracy)
```

Main question:

Do early NeuroMFA metrics predict final generalization?

### Analysis B: partial correlation

Control for obvious confounds:

- Training loss
- Validation accuracy
- Parameter count
- Weight norm
- Epoch number
- Architecture
- Subject

Example:

```text
test_accuracy ~ Delta alpha + alpha_peak + validation_accuracy + training_loss + model
```

If NeuroMFA still explains variance after validation accuracy, that is a strong result.

### Analysis C: mixed-effects modeling

Use a mixed-effects model:

```text
test_accuracy_i =
    beta_0
  + beta_1 * Delta_alpha_i
  + beta_2 * alpha_peak_i
  + beta_3 * validation_accuracy_i
  + u_subject
  + u_architecture
  + epsilon_i
```

Why:

- Runs are not independent.
- Multiple seeds share subjects.
- Multiple subjects share architecture.

A mixed-effects model gives a cleaner test than just plotting all points together.

### Analysis D: model-selection experiment

This is the most practically useful analysis.

At epoch 20, suppose you have five random seeds or hyperparameter variants. Choose the checkpoint using:

- Validation accuracy only
- Training loss only
- NeuroMFA metric only
- Validation accuracy + NeuroMFA metric

Then compare final test performance.

The key result would be:

Selecting models using validation accuracy plus NeuroMFA improves held-out-session or held-out-subject performance compared with validation accuracy alone.

That would make the project much more compelling.

### Analysis E: early stopping

Test whether NeuroMFA can identify overfitting.

For each run:

- Track validation accuracy.
- Track test accuracy.
- Track NeuroMFA metrics.
- Identify when validation accuracy continues improving but NeuroMFA metrics shift toward a pattern associated with poor generalization.

This is speculative, but potentially very interesting.

## 15. Controls and ablations

These are essential. Without controls, any NeuroMFA correlation could be dismissed as a proxy for model size, training progress, or weight magnitude.

### Control 1: random initialization

Compute NeuroMFA metrics before training.

Question:

Are trained decoders structurally different from random networks?

### Control 2: shuffled weights

For each trained model:

Shuffle weights within each layer.
Preserve the weight distribution.
Recompute NeuroMFA.

Question:

Are NeuroMFA metrics capturing actual learned organization rather than only the marginal weight distribution?

### Control 3: layer-permuted graph

Randomly permute edges between layers while preserving degree or strength distribution.

Question:

Are shortest-path/multiscale structures meaningful, or are the metrics reducible to layer-wise weight statistics?

### Control 4: label-shuffled training

Train a decoder on shuffled labels.

Question:

Does memorization without meaningful neural decoding produce a different NeuroMFA trajectory?

### Control 5: model-size control

Train width-scaled versions of the same architecture:

- 0.5× width
- 1× width
2× width

Question:

Does NeuroMFA explain generalization beyond capacity?

### Control 6: validation-accuracy-matched pairs

Find model checkpoints with similar validation accuracy but different test accuracy.

Question:

Can NeuroMFA distinguish models that validation accuracy cannot?

This is one of the strongest possible analyses.

## 16. Robustness perturbation experiments

After the core pipeline works, test decoder robustness directly.

### Perturbation A: channel dropout

At test time:

Randomly mask 10%, 20%, 30% of EEG channels.
Measure accuracy drop.

Question:

Do NeuroMFA metrics predict robustness to missing electrodes?

### Perturbation B: additive noise

Add Gaussian noise to normalized EEG inputs.

Question:

Do structurally different decoders degrade differently?

### Perturbation C: temporal cropping shift

Shift the input crop slightly.

Question:

Are some decoders more robust to timing variation?

These are useful because they turn “generalization” into measurable stress tests.

## 17. Repository structure

I would organize the project like this:

```text
bci-neuromfa/
  README.md
  pyproject.toml
  configs/
    dataset/
      bnci2014_001.yaml
      physionet_mi.yaml
    model/
      eegnet.yaml
      shallowconvnet.yaml
      deep4net.yaml
    experiment/
      cross_session.yaml
      loso.yaml
      calibration.yaml
  src/
    data/
      load_moabb.py
      preprocess.py
      splits.py
    models/
      build_model.py
      eegnet_wrappers.py
    train/
      train.py
      evaluate.py
      checkpointing.py
    graphs/
      extract_weight_graph.py
      extract_activation_graph.py
      graph_normalization.py
      controls.py
    neuromfa/
      shortest_paths.py
      box_growing.py
      multifractal.py
      metrics.py
    analysis/
      aggregate_results.py
      correlations.py
      mixed_effects.py
      plots.py
  scripts/
    run_pilot.sh
    run_bnci_cross_session.sh
    run_bnci_loso.sh
    compute_neuromfa.sh
    analyze_results.sh
  results/
    checkpoints/
    graph_metrics/
    tables/
    figures/
  notebooks/
    01_sanity_check.ipynb
    02_neuromfa_spectra.ipynb
    03_generalization_prediction.ipynb
```

## 18. Key implementation functions

- Weight graph extraction

Core function:

```python
def build_weight_nin(model, graph_type="filter", include_inputs=False):
    """
    Convert an EEG decoder checkpoint into a weighted neuron-interaction graph.

```

Nodes:
feature channels / filters / hidden units

Edges:
- normalized absolute weight strengths converted to distances
"""

For each layer:

```python
def conv_weight_to_edges(weight, groups=1):
    """
    weight: torch.Tensor with shape [out_channels, in_channels_per_group, *kernel_dims]
    return: list of (source_node, target_node, strength)
    """

```

For grouped/depthwise convolutions, be careful:

A depthwise conv does not connect every input channel to every output channel.
Only add edges allowed by the grouping structure.
This matters for EEGNet.
Activation graph extraction

Core function:

```python
def build_activation_nin(model, dataloader, layers, max_batches=10):
    """
    Build a data-conditioned neuron-interaction graph from hidden activations.
    """

```

Implementation:

Register forward hooks.
Run validation data through model.
Collect activations.
Average over time or flatten over trial × time.
Compute channel-channel correlations between adjacent layers.
Convert correlation magnitude to edge strength.
Convert strength to distance.
Multifractal computation

Core function:

```python
def compute_neuromfa_metrics(graph, q_values, radius_quantiles):
    """
```

Compute NeuroMFA-style metrics:
- - tau(q)
- - alpha(q)
- - f(alpha)
- - spectrum width
- - peak alpha
- - asymmetry
- - log-log fit quality
"""

Implementation details:

Compute shortest-path distances.
Choose radii from distance quantiles.
- Compute mass m
- v
​

(r).
- Compute probability p
- v
​

(r).
Compute Z(q,r).
Fit τ(q).
Legendre transform.
Extract metrics.
## 19. Main figures to produce

The final project should aim for five figures.

- Figure 1: project schematic

EEG trials → decoder training → checkpointed models → neuron-interaction networks → NeuroMFA spectra → prediction of generalization.

- Figure 2: baseline performance

Subject-wise performance for:

- CSP + LDA
- EEGNet
- ShallowConvNet
Deep4Net

Show within-subject cross-session and leave-one-subject-out.

- Figure 3: NeuroMFA spectra over training

For one good-generalizing run and one poor-generalizing run:

Plot f(α) curves at early, middle, late checkpoints.
Show how spectrum width and peak shift over training.
Figure 4: structural metrics vs held-out performance

Scatter plots:

- Δα vs test balanced accuracy
- α
- peak
​

- vs test balanced accuracy
early structural slope vs final generalization gap

Color by architecture or subject.

- Figure 5: model-selection improvement

Compare:

- validation-only selection
- NeuroMFA-only selection
validation + NeuroMFA selection

Outcome:

- held-out test accuracy
- calibration efficiency
robustness under channel masking

This is the figure that would make the work feel practical.

## 20. Timeline

### Week 1: setup and dataset sanity

### Goals

Set up repo.
Load BNCI2014_001 through MOABB/Braindecode.
Implement preprocessing.
Train CSP + LDA sanity baseline.
Train one EEGNet model on one subject.

### Deliverables

Working data pipeline.
One notebook showing trials, labels, shapes, and baseline accuracy.
Reproducible config for one subject.
### Week 2: neural baselines

### Goals

Train EEGNet, ShallowConvNet, and Deep4Net on all 9 subjects.
Implement train/validation/test split.
Save checkpoints.
Produce subject-level baseline table.

### Deliverables

Cross-session performance table.
Checkpoint files for every epoch.
Training curves.
### Week 3: weight-based NIN extraction

### Goals

Implement Graph A: filter-level weight NIN.
Handle Conv2D, Linear, grouped convolution, depthwise convolution.
Validate graph sizes and edge distributions.
Implement random and shuffled controls.

### Deliverables

Graph extraction module.
Unit tests on toy networks.
Visualizations of graph statistics over training.
### Week 4: NeuroMFA implementation

### Goals

Implement shortest-path neighborhoods.
Implement box-growing mass calculation.
Implement partition function.
Implement τ(q), α(q), and f(α).
Compute spectrum width, peak, asymmetry, and fit quality.

### Deliverables

NeuroMFA metrics for all checkpoints in pilot runs.
Spectrum plots for selected models.
Null-control comparison.
### Week 5: full cross-session analysis

### Goals

Run NeuroMFA on all Experiment 1 checkpoints.
Aggregate metrics.
Correlate metrics with test accuracy and generalization gap.
Compare against training loss and validation accuracy.

### Deliverables

Main correlation plots.
Regression tables.
Early-checkpoint prediction analysis.
### Week 6: activation-based NIN

### Goals

Implement Graph C using validation activations.
Compare weight-NIN and activation-NIN.
Determine which is more predictive.

### Deliverables

Activation graph extraction module.
Weight vs activation NeuroMFA comparison.
Stability analysis across validation batches.
### Week 7: leave-one-subject-out and calibration

### Goals

Run LOSO experiments.
Run limited-calibration experiments for at least EEGNet and Deep4Net.
Test whether NeuroMFA metrics predict calibration efficiency.

### Deliverables

LOSO performance table.
Calibration curves.
NeuroMFA vs adaptation-efficiency analysis.
### Week 8: controls, replication, and writeup

### Goals

Run shuffled-weight and label-shuffled controls.
Finalize plots.
Write paper-style report.
Prepare presentation.

### Deliverables

6–8 page report.
Clean GitHub repo.
Poster or slide deck.
One-page future-work plan.
## 21. Success criteria

- Minimum successful outcome

The project is successful if you can show:

EEG decoders train correctly on BNCI2014_001.
You can convert trained decoders into neuron-interaction networks.
NeuroMFA-style metrics can be computed stably across checkpoints.
The metrics show nontrivial training dynamics distinct from random or shuffled controls.

Even without a strong predictive result, that is still a meaningful methodological contribution.

- Strong outcome

The project is strong if:

NeuroMFA metrics correlate with held-out-session or held-out-subject performance.
The correlation survives controls for validation accuracy and training loss.
Activation-based NINs outperform weight-only NINs for predicting BCI generalization.
The relationship is visible across at least two architectures.
Publishable outcome

The project becomes workshop-paper-worthy if:

NeuroMFA metrics improve model selection or early stopping.
The results replicate on PhysioNet or another dataset.
The method predicts calibration efficiency or robustness under channel dropout.
Controls show the effect is not reducible to weight magnitude, model size, or training epoch.
## 22. Main risks and fallback plans

### Risk 1: EEGNet is too small for NeuroMFA

Problem:

EEGNet may have too few hidden feature channels for stable multifractal spectra.

Fallback:

Use Deep4Net as the main model.
Use EEGNet only as a compact baseline.
Add width-scaled models to increase graph size.
Use activation-level nodes rather than only filter-level nodes.
### Risk 2: Weight-based graphs are not meaningful for ConvNets

Problem:

Convolutional weight sharing makes “neuron” less obvious than in a fully connected network.

Fallback:

Define nodes as filters/channels rather than individual activations.
Add activation-based NINs.
Compare weight-NIN and activation-NIN directly.
Present this as part of the methodological contribution.
### Risk 3: NeuroMFA metrics just track training progress

Problem:

Metrics may correlate with epoch or training loss, not generalization.

Fallback:

Use partial correlations.
Compare checkpoints with matched validation accuracy.
Add shuffled-label controls.
Use early prediction of final test performance as the key analysis.
### Risk 4: Cross-subject performance is weak

Problem:

Motor-imagery EEG cross-subject decoding is hard.

Fallback:

Focus first on cross-session within-subject generalization.
Use limited calibration rather than zero-shot transfer.
Use binary classification variants before four-class classification.
Move to PhysioNet left-vs-right imagery for larger subject count.
### Risk 5: No correlation appears

This is possible.

Fallback interpretation:

NeuroMFA-style weight-structure metrics may not predict BCI generalization in small EEG decoders, but activation-conditioned interaction networks may be more appropriate for neural-signal models.

That is still a valid and useful result, especially if the negative finding is well controlled.

## 23. One-paragraph abstract version

Abstract draft:
This project investigates whether the internal multiscale organization of EEG-based BCI decoders predicts their ability to generalize across sessions and subjects. Building on NeuroMFA, trained EEG decoders will be represented as neuron-interaction networks derived from learned weights and hidden activations. Multifractal metrics, including spectrum width, peak location, and structural evolution over training, will be computed for model checkpoints and tested as predictors of held-out motor-imagery decoding performance. Experiments will use BNCI2014_001 / BCI Competition IV 2a as the primary benchmark, with EEGNet, ShallowConvNet, and Deep4Net baselines. The central hypothesis is that robust decoders exhibit distinct multiscale interaction structure not captured by training loss or validation accuracy alone. If successful, the project would provide a structure-aware framework for understanding and selecting neural-signal decoders.

## 24. My recommended first concrete milestone

The first milestone should be extremely specific:

Train Deep4Net on BNCI2014_001 subject 1, save checkpoints every epoch, build a filter-level weight NIN for each checkpoint, compute Δα and α
- peak
​

, and plot those metrics against validation/test accuracy over training.

That one milestone contains the whole project in miniature. Once that works, scaling to more subjects, models, and graph definitions becomes straightforward.
