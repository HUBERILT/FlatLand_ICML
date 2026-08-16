# [ICML 2026] FlatLand: Personalized Graph Federated Learning via Tailored Lorentz Space

> Official PyTorch implementation of **FlatLand** (ICML 2026) for
> personalized graph federated learning.

## ✨ Overview

FlatLand learns a tailored Lorentz space for each federated client while
sharing graph representations across clients. Its paper-compatible pipeline:

<p align="center">
  <img src="assets/flatland_framework.png" alt="Overview of the FlatLand framework" width="100%">
</p>

<p align="center"><em>The FlatLand framework from the paper.</em></p>

FlatLand follows three stages: it initializes a tailored Lorentz space for
each client, performs local learning in client-specific spaces, and aggregates
shared parameters on the server while keeping personalized components local.

## 🚀 Quick Start

After installing the environment and preparing the client partitions, run one
trial with:

```bash
./run.sh Cora 10 0 42
```

This launches the 10-client Cora configuration on GPU 0 with trial seed 42.
The dataset-specific paper settings are selected automatically.

## 🧩 Environment Setup

The reproduction environment uses Python 3.11, PyTorch 2.2.1, PyTorch
Geometric 2.6.1, and CUDA 12.1.

```bash
conda create -n flatland python=3.11 -y
conda activate flatland
pip install -r requirements.txt
```

Install the PyTorch build appropriate for the local CUDA driver when the pinned
wheel is not compatible with the system.

## 📦 Data Preparation

The preprocessed Cora and CiteSeer partitions for 10 and 20 clients are
included. To run the other datasets, place their disjoint client partitions
under `datasets/` using the same layout:

```text
datasets/
├── Cora_disjoint/{10,20}/partition_<client_id>.pt
├── CiteSeer_disjoint/{10,20}/partition_<client_id>.pt
├── ogbn-arxiv_disjoint/{10,20}/partition_<client_id>.pt
└── Photo_disjoint/{10,20}/partition_<client_id>.pt
```

Each partition file is a serialized dictionary containing `client_data`, a
PyTorch Geometric `Data` object with:

- `x` and `y`;
- `edge_index`; and
- `train_mask`, `val_mask`, and `test_mask`.

`configs/initial_curvature.json` stores the client-wise curvature
initializations for the released partitions. These values depend on the exact
partition files and client ordering. When a requested configuration is absent,
FlatLand computes it with `GraphRicciCurvature` before training.

## ▶️ Run FlatLand

`run.sh` launches exactly one configuration and one seed:

```text
./run.sh DATASET CLIENTS [GPU] [SEED]
```

| Argument | Description | Default |
|---|---|---|
| `DATASET` | `Cora`, `CiteSeer`, `ogbn-arxiv`, or `Photo` | required |
| `CLIENTS` | `10` or `20` | required |
| `GPU` | CUDA device index | `0` |
| `SEED` | client-order/trial seed | `42` |

Examples:

```bash
./run.sh CiteSeer 20 1 42
./run.sh ogbn-arxiv 10 0 43
./run.sh Photo 20 1 44
```

Use `PYTHON` to select another interpreter and `FLATLAND_WORKERS` to change the
default of 10 worker processes:

```bash
PYTHON=/path/to/python FLATLAND_WORKERS=5 ./run.sh Cora 10 0 42
```

The worker count is capped at the number of clients. On a shared machine, use
one experiment per GPU and reduce `FLATLAND_WORKERS` if CPU or GPU memory is
constrained.

## 🎯 Reproduction Settings

All configurations use full client participation, Adam, hidden dimension 128,
weight decay `1e-6`, no local L2 penalty, a tangent-space classifier,
cross-entropy loss, and `rescale=0`.

| Dataset | Clients | Rounds | Local epochs | LR | `bc` | Paper accuracy (%) |
|---|---:|---:|---:|---:|---:|---:|
| Cora | 10 | 100 | 1 | 0.002 | 0.3 | 80.46 ± 0.28 |
| Cora | 20 | 250 | 1 | 0.002 | 0.3 | 82.49 ± 0.25 |
| CiteSeer | 10 | 50 | 1 | 0.001 | 0.3 | 73.90 ± 0.23 |
| CiteSeer | 20 | 100 | 1 | 0.001 | 0.3 | 72.24 ± 0.24 |
| ogbn-arxiv | 10 | 300 | 3 | 0.01 | 0.7 | 67.52 ± 0.16 |
| ogbn-arxiv | 20 | 400 | 2 | 0.01 | 0.7 | 67.64 ± 0.04 |
| Photo | 10 | 350 | 3 | 0.001 | 0.7 | 92.49 ± 0.19 |
| Photo | 20 | 400 | 3 | 0.001 | 0.7 | 91.06 ± 0.15 |

The machine-readable settings and archived final-epoch metadata are provided
in `configs/homophily.yaml`.

### Five-trial protocol

Run trial labels 42--46 separately. The commands are intentionally listed
without a shell loop:

```bash
./run.sh Cora 10 0 42
./run.sh Cora 10 0 43
./run.sh Cora 10 0 44
./run.sh Cora 10 0 45
./run.sh Cora 10 0 46
```

For every trial, select the configured final communication round and the final
local epoch. Report the arithmetic mean and sample standard deviation
(`ddof=1`) over the five trial-level accuracies.

`ep=0` is evaluated before the local update and is not a reported result.
Always use `ep == local_epochs`.

## 📁 Outputs

A completed run writes:

```text
logs/
├── checkpoints/<dataset>_disjoint/clients_<n>/<timestamp>_flatland/
├── csvs/<dataset>_disjoint/clients_<n>/<timestamp>_flatland.csv
├── logs/<dataset>_disjoint/clients_<n>/<timestamp>_flatland/
└── summary/<dataset>_c<n>_s<seed>/<dataset>/<n>/
```

- Raw CSV files contain per-client metrics for `ep=0` and the final local epoch
  of every communication round.
- Summary CSV files contain the arithmetic mean of client test accuracies at
  every 50th round and the configured final round.
- Checkpoints contain the client optimizer/model states and server model.

## 🗂️ Repository Structure

```text
.
├── configs/                 # Paper settings and curvature cache
├── data/loader.py           # Client-partition loader
├── models/nets.py           # FlatLand network
├── models/flatland/         # Federated client and server
├── modules/                 # Aggregation, multiprocessing, and logging
├── main.py                  # Experiment entry point
├── parser_1.py              # Command-line interface
├── run.sh                   # One-configuration launcher
└── requirements.txt         # Pinned Python dependencies
```

## 📚 Citation

If you find this repository useful, please cite:

```bibtex
@inproceedings{liu2026flatland,
  title     = {FlatLand: Personalized Graph Federated Learning via Tailored Lorentz Space},
  author    = {Jiahong Liu and Ram Samarth B B and Xinyu Fu and Menglin Yang and Weixi Zhang and Rex Ying and Irwin King},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {306},
  year      = {2026},
  url       = {https://openreview.net/forum?id=H6PagZKyil}
}
```
