<div align="center">

# Spurious Correlations Under Federated Training and Pruning

UCLA CS 260D final project: how spurious correlations interact with **federated / asynchronous training**, **neural network pruning**, and **coreset data selection**, on the SpuCo benchmark.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![SpuCo](https://img.shields.io/badge/SpuCo-2.0.3-6A5ACD)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![Course](https://img.shields.io/badge/UCLA-CS%20260D-2774AE)

<img src="docs/images/lenet5-group-accuracy-grid.png" alt="LeNet-5 per-group test accuracy on SpuCoMNIST" width="760">

</div>

## Overview

Models trained on data where a simple **spurious feature**, such as background color, predicts the label tend to learn that shortcut.
They then fail on **minority groups** where the shortcut does not hold. Using **SpuCoMNIST** from the
[SpuCo benchmark](https://github.com/BigML-CS-UCLA/SpuCo), this team project asks three questions:

| Sub-project | Research question | Folder |
|---|---|---|
| **SpuCo Federated Learning**: *"Client-Fair Is Not Group-Robust"* | Does group-robust training (SPARE) still work when the data is split across clients, and when slow clients hold the minority data in asynchronous FL? | [`SpuCo Federated Learning/`](SpuCo%20Federated%20Learning/) |
| **SpuCo Pruning** | How does correlation strength affect worst-group accuracy, and does magnitude pruning (plus fine-tuning and DFR) help or hurt minority groups? | [`SpuCo Pruning/`](SpuCo%20Pruning/) |
| **SpuCo Coresets and Slow Clients** | Do coresets keep or drop minority groups, and can slow FL clients that hold the minority data do *less work per round* instead of relying on a server-side fix? | [`SpuCo Coresets and Slow Clients/`](SpuCo%20Coresets%20and%20Slow%20Clients/) |

Each folder has its own README with full methods, results, and reproduction steps.

## Key Results

### Federated learning ([details](SpuCo%20Federated%20Learning/README.md))

SpuCoMNIST with ρ = 0.95 and 10 clients. All minority-group data sits on clients 0–1, and slow clients are 5× slower. The table shows worst-group accuracy (WGA) over 2 seeds:

| Training | Slow clients | WGA |
|---|---|---|
| Central SPARE (reference) | — | 89.9 ± 2.1 |
| FedAvg + client-local SPARE | none | 0.9 ± 1.2 |
| FedAvg + **federated SPARE** | none | 89.5 ± 0.9 |
| Async + federated SPARE | majority | 88.9 ± 1.8 |
| Async + federated SPARE | **minority** | 10.3 ± 13.4 |
| Async ERM + rate correction (client-fair) | minority | 0.0 ± 0.0 |
| Ours: async + federated SPARE + 1/rate scaling | minority | 74.5 ± 0.6 |
| Ours: async + federated SPARE + group-weighted cache | minority | **87.7 ± 0.7** |

- **Group inference must be federated.** Client-local SPARE fails under the concentrated split. Federated SPARE matches centralized SPARE.
- **Asynchrony erases minorities on slow devices.** The effective correlation rises from 0.95 to 0.988, and WGA drops to about 10%.
- **Client fairness alone is not group robustness.** Rate correction on ERM stays at 0% WGA. Combining it with federated SPARE, plus a group-weighted cache, recovers 87.7%.
- Sanity check: the reproduced centralized SPARE at ρ = 0.995 reaches 70.4 ± 2.6 WGA, compared with 78.6 ± 4.6 in the SpuCo paper.

### Pruning ([details](SpuCo%20Pruning/README.md))

- WGA collapses as the correlation strength grows. For LeNet-5 with a large color patch, WGA goes from 87.4% (ρ = 0.5) to 24.3% (ρ = 0.9) to 0.0% (ρ = 0.995).
- Pruning 50% of weights and then fine-tuning recovers accuracy in the clean and moderate regimes. It never beats simply training the unpruned model longer on WGA.
  Structured pruning hurts minority groups the most right after pruning.
- In the extreme regime (ρ = 0.995), **Deep Feature Reweighting** on pruned checkpoints raises minority-group accuracy by up to **+16 points**, but WGA stays below 1%.

<p align="center">
  <img src="docs/images/lenet5-pruning-comparison.png" alt="LeNet-5 per-group accuracy for each pruning method" width="860">
</p>

### Coresets and slow clients ([details](SpuCo%20Coresets%20and%20Slow%20Clients/README.md))

Preliminary results (2–3 seeds, SpuCoMNIST):

- **CRAIG keeps rare examples but re-weights them away.** At a 5% budget it keeps about 50% of minority examples (vs 5% for random), but its weights shrink them back to their original share. **EPIC-style filtering deletes them**: about 76% of what it removes are minority examples.
- **Per-cluster budgets fix it.** Giving every SPARE-inferred cluster its own budget gets WGA close to full-data SPARE at 5% of the data (ρ = 0.99: stratified random 69.8, GC-FL 62.2, full SPARE 70.6; random 5% gets 0.4).
- **Let slow clients do less work.** With all minority data on 5×-slower clients, async FL drops to 1.4 WGA; having slow clients take fewer local steps recovers **89.5 ± 0.5**, matching the best server-side fix. The coreset variant (79.6) pays for its selection cost.

<p align="center">
  <img src="SpuCo%20Coresets%20and%20Slow%20Clients/figures/taskB/wga_vs_time.png" alt="Worst-group accuracy over simulated time for slow-client policies" width="640">
</p>

## Project Structure

```
260D-Final-Project/
├── SpuCo Federated Learning/
│   ├── README.md                    # Replication guide: install, data, run modes, expected numbers, pitfalls
│   ├── spuco_fl_experiments.ipynb   # SPARE, federated SPARE, FedAvg, async FL, Experiments A–C
│   ├── spuco_data.py                # Downloads MNIST and rebuilds the exact SpuCoMNIST draw used
│   └── Replication                  # (empty placeholder)
├── SpuCo Pruning/
│   ├── README.md                    # Methods, results tables, how to run
│   ├── spuco_mnist.ipynb            # Correlation sweep, pruning sweep, DFR (with outputs)
│   ├── requirements.txt
│   ├── plots/                       # Correlation-sweep heatmaps
│   ├── pruning_plots/               # Per-run pruning comparison + fine-tuning loss plots
│   └── pretrained_models/           # Plots for the checkpoints used by DFR
├── SpuCo Coresets and Slow Clients/
│   ├── README.md                    # Idea, findings, folder layout, how to reproduce
│   ├── selection/ fl/ experiments/  # Coreset methods, async-FL simulator, job scripts
│   ├── analysis/ results/ figures/  # Tables and figures generated from results
│   └── reports/                     # one_page.pdf and longer PDF write-ups
└── docs/images/                     # Downscaled figures for this README
```

## Getting Started

```bash
git clone https://github.com/xxmlucy/260D-Final-Project.git
cd 260D-Final-Project

# Federated learning (CPU is enough)
cd "SpuCo Federated Learning"
pip install torch torchvision spuco==2.0.3 scikit-learn matplotlib numpy jupyter
python spuco_data.py --root data
jupyter lab spuco_fl_experiments.ipynb      # set MODE = "quick" or "full" in the first cell

# Pruning
cd "../SpuCo Pruning"
pip install -r requirements.txt
jupyter lab spuco_mnist.ipynb
```

See each sub-project's README for run times, configuration options, and known pitfalls.

## Tech Stack

Python, PyTorch, torchvision, [SpuCo](https://github.com/BigML-CS-UCLA/SpuCo) (SpuCoMNIST, LeNet), scikit-learn (k-means for SPARE), `torch.nn.utils.prune`, pandas, matplotlib, Jupyter.

## Acknowledgments

- Team final project for **UCLA CS 260D**. Forked from [NeoSPQR404/260D-Final-Project](https://github.com/NeoSPQR404/260D-Final-Project).
  Repository commits are by NeoSPQR404 (federated learning files), Dylan J. Louie (pruning files), and Lucy Xu (coresets and slow-clients files).
- SpuCo benchmark and SpuCoMNIST: Joshi et al. SPARE: Yang, Gan, Dziugaite & Mirzasoleiman (AISTATS 2024).
