# SpuCo Pruning: Does Pruning Help or Hurt Under Spurious Correlations?

This part of the CS 260D project studies how **spurious-correlation strength** affects group robustness on
**SpuCoMNIST**, and what **magnitude pruning** (followed by fine-tuning and Deep Feature Reweighting) does to
worst-group and minority-group accuracy. It compares two CNNs: **LeNet-5** and **AlexNet**.

Everything is in one notebook: [`spuco_mnist.ipynb`](spuco_mnist.ipynb).

<p align="center">
  <img src="plots/lenet5_group_accuracy.png" alt="LeNet-5 per-group accuracy across correlation strengths" width="820">
</p>

## Setup

- **Dataset:** SpuCoMNIST from the [`spuco`](https://github.com/BigML-CS-UCLA/SpuCo) library (v2.0.3). Digits are grouped into 5 classes
  (`[0,1]`, `[2,3]`, ..., `[8,9]`), and each class is tied to a background color with probability *ρ* (the correlation strength) during training.
  Label noise is 0.001. The test split is balanced over all 25 (class, color) groups.
- **Models:** LeNet-5 (avg-pool) and AlexNet (BatchNorm, inputs upsampled to 227×227), both trained with Adam (lr = 1e-3, batch size 128).
- **Metrics:** mean group accuracy, **worst-group accuracy (WGA)**, and **minority (off-diagonal) mean accuracy**, the average over the 20 groups whose color does not match the class.

## Experiments

1. **Correlation sweep.** Train each model for 3 epochs at every combination of spurious-feature magnitude (small, medium, large) and ρ ∈ {0.5, 0.75, 0.9, 0.995}.
   Plots: `plots/{lenet5,alexnet}_group_accuracy.png`.
2. **Pruning sweep.** In three regimes (*clean*: medium magnitude, ρ = 0.5; *moderate*: large magnitude, ρ = 0.9; *extreme*: medium magnitude, ρ = 0.995):
   - train a 3-epoch baseline, and prune **50%** of the weights in every Conv/Linear layer except the output layer using four methods:
     local L1 unstructured, local L2 structured (channels), global L1 unstructured, and global L2 structured (norm-scaled channels)
   - fine-tune each pruned model for 3 more epochs, and compare against a 6-epoch unpruned baseline
   - use gradient clipping (max norm 1.0), because rare minority examples caused gradient spikes at ρ = 0.995

   Plots: `pruning_plots/<model>_<magnitude>_corr_<ρ>_run_<n>/{group_accuracy,training_loss}.png`.
3. **Deep Feature Reweighting (DFR) on pruned models.** For the extreme regime, freeze each pruned checkpoint and retrain only the last linear
   layer for 5 epochs on a **group-balanced** subset of 20 validation examples per group (500 total, drawn from a ρ = 0.5 validation set).

## Results

All numbers are on the balanced test split, copied from the notebook outputs (seed 0).

### 1. Spurious correlations break both models as ρ grows

Worst-group accuracy after 3 epochs:

| Magnitude | Model | ρ = 0.5 | ρ = 0.75 | ρ = 0.9 | ρ = 0.995 |
|---|---|---|---|---|---|
| Small | LeNet-5 | 92.8% | 92.8% | 84.4% | 28.7% |
| Small | AlexNet | 91.9% | 91.4% | 6.5% | 0.0% |
| Medium | LeNet-5 | 94.5% | 87.9% | 68.0% | 0.0% |
| Medium | AlexNet | 95.0% | 85.9% | 61.6% | 0.0% |
| Large | LeNet-5 | 87.4% | 69.3% | 24.3% | 0.0% |
| Large | AlexNet | 86.6% | 89.3% | 67.3% | 0.0% |

At ρ = 0.995, WGA is near 0 in every setting. With a large patch, and for AlexNet at every magnitude, the models essentially predict the
color: mean group accuracy is 20–29% and minority accuracy is 12% or less. LeNet-5 holds up better with small and medium patches,
reaching 92.7% and 64.7% mean group accuracy.

| LeNet-5 | AlexNet |
|---|---|
| <img src="plots/lenet5_group_accuracy.png" width="420"> | <img src="plots/alexnet_group_accuracy.png" width="420"> |

### 2. Pruning (50%) and fine-tuning

Worst-group accuracy (WGA) and minority mean accuracy for each stage:

| Regime | Stage | LeNet-5 WGA | LeNet-5 minority | AlexNet WGA | AlexNet minority |
|---|---|---|---|---|---|
| Moderate (large, ρ=0.9) | Baseline, 3 epochs | 26.2% | 74.6% | 52.4% | 87.4% |
| | Baseline, 6 epochs | **76.1%** | **88.9%** | **90.6%** | 95.1% |
| | Local unstructured → fine-tuned | 29.7% → 66.2% | 73.3% → 85.0% | 66.2% → 88.4% | 89.8% → **95.4%** |
| | Local structured → fine-tuned | 0.3% → 62.5% | 50.9% → 84.9% | 0.0% → 85.6% | 35.6% → 94.5% |
| | Global unstructured → fine-tuned | 28.2% → 64.0% | 74.8% → 86.2% | 53.1% → 88.7% | 87.6% → 95.1% |
| | Global structured (L2) → fine-tuned | 0.0% → 71.5% | 42.3% → 86.6% | 22.5% → 73.2% | 71.0% → 91.8% |
| Extreme (medium, ρ=0.995) | Baseline, 3 epochs | 0.3% | 52.6% | 0.0% | 3.1% |
| | Baseline, 6 epochs | 18.6% | **62.1%** | 0.0% | 1.2% |
| | Best pruned + fine-tuned | 0.0% | 54.7% (global structured) | 0.0% | **26.9%** (global structured) |

- In the **clean** regime (ρ = 0.5), unstructured pruning costs at most about 4.5 WGA points. Structured pruning can drop sharply right after pruning:
  local structured WGA falls to 8.3% for LeNet-5 and 16.6% for AlexNet, and LeNet-5 global structured falls to 0.0%. Fine-tuning recovers every model to 92–97% WGA.
- In the **moderate** regime, unstructured pruning keeps or slightly improves the 3-epoch baseline's WGA. Structured pruning hurts minority groups the most.
  After fine-tuning, no pruned model beats simply training the unpruned model for 6 epochs on WGA.
- In the **extreme** regime, WGA stays at 0% for every pruned model. For AlexNet, pruning + fine-tuning does raise minority accuracy,
  from 1.2% to as high as 26.9% (global structured), while LeNet-5's best is the unpruned 6-epoch baseline.

<p align="center">
  <img src="pruning_plots/lenet5_magnitude_large_corr_0.900_run_10/group_accuracy.png" alt="LeNet-5 pruning comparison, large magnitude, rho 0.9" width="860">
  <br>
  <img src="pruning_plots/lenet5_magnitude_large_corr_0.900_run_10/training_loss.png" alt="LeNet-5 fine-tuning loss" width="520">
</p>

### 3. DFR on pruned checkpoints (extreme regime)

Retraining only the last layer on 500 balanced examples **raises minority accuracy by up to +16.0 points**, but it does not lift worst-group accuracy (≤ 0.8%):

| Model | Pruning method | Minority acc. before → after DFR | Gain | WGA after |
|---|---|---|---|---|
| LeNet-5 | Global unstructured | 46.9% → 59.3% | +12.4 | 0.8% |
| LeNet-5 | Global structured | 34.6% → 35.3% | +0.7 | 0.0% |
| LeNet-5 | Local unstructured | 40.2% → 54.1% | +13.8 | 0.5% |
| LeNet-5 | Local structured | 17.9% → 15.3% | −2.6 | 0.0% |
| AlexNet | Global unstructured | 2.9% → 15.6% | +12.7 | 0.0% |
| AlexNet | Global structured | 14.9% → 13.2% | −1.7 | 0.0% |
| AlexNet | Local unstructured | 2.6% → 18.5% | +16.0 | 0.0% |
| AlexNet | Local structured | 16.5% → 26.5% | +10.0 | 0.0% |

The gains were consistent for unstructured pruning (+12.4 to +16.0 points). Structured pruning gave mixed results (−2.6 to +10.0 points).

## How to Run

```bash
cd "SpuCo Pruning"
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt                       # or at minimum: pip install spuco==2.0.3 torch torchvision matplotlib pandas jupyter
jupyter lab spuco_mnist.ipynb
```

- The notebook picks CUDA, then Apple MPS, then CPU. The saved outputs were produced on CUDA.
- MNIST is downloaded to `root="/data/mnist/"`. Change this path in the dataset cell if needed.
- The notebook restores `matplotlib.cm.get_cmap`, which spuco 2.0.3 still uses.
- Each pruning sweep writes to a new `pruning_plots/<...>_run_<n>/` folder, including `*_pruned_state_dict.pth` checkpoints. These are git-ignored.
- The DFR cells load checkpoints from `pretrained_models/lenet5_magnitude_medium_corr_0.995_run_9/` and
  `pretrained_models/alexnet_magnitude_medium_corr_0.995_run_10/`. Only the plots of those runs are committed, so to rerun DFR,
  first run the pruning sweep and copy (or rename) the extreme-regime run folders there.

## Files

```
SpuCo Pruning/
├── spuco_mnist.ipynb        # All code + outputs: correlation sweep, pruning sweep, DFR
├── requirements.txt         # Pinned environment (pip freeze, UTF-16 encoded)
├── plots/                   # Correlation-sweep heatmaps (per model; *_run_N copies are identical reruns)
├── pruning_plots/           # One folder per (model, magnitude, ρ, run): group_accuracy.png + training_loss.png
├── pretrained_models/       # Plots for the checkpoints used by the DFR experiment (weights are git-ignored)
└── .gitignore               # .venv/, *.pth
```
