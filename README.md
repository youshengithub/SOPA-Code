<div align="center">

# SOPA

**[English](README.md) · [中文](README.zh-CN.md)**

**Sensitivity-Oriented Poisoning Attack for Self-Supervised Graph Embedding Models via Bilevel Evolutionary Optimization**

[![IEEE](https://img.shields.io/badge/IEEE%20Xplore-11071978-1f4e9c)](https://ieeexplore.ieee.org/document/11071978)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FTEVC.2025.3586128-1f4e9c)](https://doi.org/10.1109/TEVC.2025.3586128)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.9-3776ab)](pyproject.toml)

*Official implementation of the paper published in IEEE Transactions on Evolutionary Computation.*

**[Project page](https://youshengithub.github.io/SOPA-Code/) · [Video explainer](https://youshengithub.github.io/SOPA-Code/#video) · [Paper PDF](https://youshengithub.github.io/SOPA-Code/paper.pdf)**

</div>

---

## Overview

Self-supervised graph embedding models such as GraphMAE learn from the graph
itself. That makes them a soft target: poison the graph — not the labels — and
every downstream task built on the embedding suffers.

SOPA does exactly that, and it optimises the poison **at two levels**:

| Level | What happens | How |
| --- | --- | --- |
| **Upper level — attack** | node attributes, edges and features are perturbed | node / feature perturbation by gradient descent, edge perturbation by a genetic algorithm |
| **Lower level — model training** | the victim model is retrained on the dirty graph | the two levels alternate until both stabilise |

What makes the search efficient is *sensitivity*: SOPA first measures how much
each node, edge and feature dimension actually matters to the victim, and uses
those measurements to steer where perturbations are spent.

<p align="center">
  <img src="docs/figures/fig1_bilevel.png" alt="Bilevel structure" width="880">
</p>

<p align="center"><em>
Fig. 1. Overall design of the attack. SOPA attacking and model training alternate
until both levels reach stability.
</em></p>

## Framework

One attack iteration runs five stages: construct the dirty graph from the current
edge perturbation set, pass it to the victim encoder, compute feature sensitivity
and fitness, compute node sensitivity, then compute edge sensitivity and evolve
the edge set with selection / mutation / crossover.

<p align="center">
  <img src="docs/figures/fig2_framework.png" alt="SOPA framework" width="960">
</p>

<p align="center"><em>
Fig. 2. Framework of SOPA. Stage 1 builds the dirty graph, stage 2 runs the
victim model, stage 3 evaluates feature sensitivity and fitness, stage 4 computes
node sensitivity, and stage 5 updates the edge perturbation set with the GA.
</em></p>

## Key results

Poisoning a growing fraction of edges degrades the downstream classifier
monotonically, while the evasion variant follows a similar slope from a higher
starting point.

<p align="center">
  <img src="docs/figures/fig8a_cora.png" alt="Cora" width="420">
  <img src="docs/figures/fig8b_citeseer.png" alt="Citeseer" width="420">
</p>

<p align="center"><em>
Fig. 8. Performance of SOPA at different attack strengths. (a) Cora, (b) Citeseer.
ACCP is the poisoning accuracy, ACCE the evasion accuracy; both fall as the
perturbation ratio grows.
</em></p>

## Installation

Dependencies are managed with [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/youshengithub/SOPA-Code.git
cd SOPA-Code
uv sync
```

`uv sync` installs PyTorch from the CUDA 11.8 wheel index declared in
`pyproject.toml` and `dgl` from PyPI, which is the **CPU build**. For GPU runs,
install the matching DGL wheel — this is DGL's own documented procedure and must
be repeated after a fresh `uv sync`:

```bash
uv pip install -f https://data.dgl.ai/wheels/cu118/repo.html "dgl==1.1.2+cu118"
```

## Quick start

```bash
# CPU, out of the box
uv run python attack.py --dataset cora --device cpu --iters 1 --output results/cora

# GPU (after installing the CUDA DGL wheel above)
uv run python attack.py --dataset cora --device cuda:0 --iters 2 --output results/cora
```

`attack.py` picks the SOPA task of the dataset from `data.yaml`, merges the tuned
hyper-parameters of `configs.yml`, and runs the bilevel loop. Useful flags:

| Flag | Meaning |
| --- | --- |
| `--dataset` | dataset key in `data.yaml`: `cora`, `citeseer`, `pubmed`, ... |
| `--iters` | bilevel iterations `N` |
| `--delta` / `--beta` | fraction of edges to delete / insert |
| `--max-epoch` / `--max-epoch-f` | epochs for the victim model / downstream classifier |
| `--num-iters` / `--num-particle` | GA iterations and population size |
| `--device` | `cpu` or `cuda:0` |

### Output

Everything lands in `--output`:

| File | Content |
| --- | --- |
| `summary.json` | GTL and accuracy trajectories, final metrics, wall-clock time |
| `trajectory.csv` | the same curves in tabular form |
| `run_config.json` | the resolved task configuration |
| `run.log` | full log of the run |

## Code map

The implementation is the one released with the paper; `attack.py` is a thin
batch driver on top of it.

```
attack.py                 driver: pick a task, run the bilevel loop, write results
attacker.py               the attack: sensitivity, dirty-graph construction, GA loop
attack_method/
├── GA.py                 genetic algorithm (selection, mutation, crossover)
└── pso.py                particle-swarm sizing used by the GA
graphmae/                 the victim model (GraphMAE: datasets, models, evaluation)
configs.yml               tuned hyper-parameters per dataset
data.yaml                 task definitions per dataset and baseline
```

## Reproduction

Verified on 2 × RTX 4090 D with `uv` 0.13.10, `torch 2.0.1+cu118` and the CPU
`dgl 1.1.2`, one bilevel iteration on Cora:

```console
$ uv run python attack.py --dataset cora --device cpu \
      --iters 1 --max-epoch 500 --max-epoch-f 300 --num-iters 5 --num-particle 10 \
      --output results/demo
2026-11-27 00:53:05 | dataset    : cora
2026-11-27 00:53:05 | bilevel    : N=1, delta=0.010, beta=0.000, GA iters=5, particles=10
2026-11-27 00:53:05 | training   : max_epoch=500, max_epoch_f=300
2026-11-27 00:54:27 | GTL   : 0.4267, 0.1640
2026-11-27 00:54:27 | ACC   : 0.8222, 0.7000, 0.6926
2026-11-27 00:54:27 | done in 61.2s; results written to results/demo
```

The downstream classifier drops from **82.22%** to **69.26%** after a single
iteration that deletes 1% of the edges, and GTL falls from 0.4267 to 0.1640
(lower GTL means a more trustworthy poisoning, see the paper).

> This is a smoke run to confirm the pipeline, not the paper's benchmark
> protocol — the paper uses the tuned `max_epoch` from `configs.yml` (1500 for
> Cora) over multiple bilevel iterations.

## Citation

```bibtex
@article{you2025sopa,
  title   = {SOPA: Sensitivity-Oriented Poisoning Attack for Self-Supervised Graph
             Embedding Model via Bilevel Evolutionary Optimization},
  author  = {You, Shen and Jiang, Wei and Mei, Hefei and Gong, Danei and Li, Zhongshen
             and Yu, Jixiang and Ji, Junkai and Lin, Qiuzhen and Li, Xiangtao and Wong, Ka-Chun},
  journal = {IEEE Transactions on Evolutionary Computation},
  year    = {2025},
  doi     = {10.1109/TEVC.2025.3586128}
}
```

## Ethics

This code is released for **safety research**: measuring how brittle
self-supervised graph embeddings are, and building defences that survive such an
attack. Do not use it against systems you are not authorised to test.

---

中文说明见 [README.zh-CN.md](README.zh-CN.md)。
