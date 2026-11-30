<div align="center">

# SOPA

**[English](README.md) · [中文](README.zh-CN.md)**

**面向自监督图嵌入模型的敏感度导向投毒攻击：基于双层进化优化**

[![IEEE](https://img.shields.io/badge/IEEE%20Xplore-11071978-1f4e9c)](https://ieeexplore.ieee.org/document/11071978)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FTEVC.2025.3586128-1f4e9c)](https://doi.org/10.1109/TEVC.2025.3586128)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.9-3776ab)](pyproject.toml)

*发表于 IEEE Transactions on Evolutionary Computation 的论文官方实现。*

**[项目主页](https://youshengithub.github.io/SOPA-Code/) · [中文讲解视频](https://youshengithub.github.io/SOPA-Code/#video) · [论文 PDF](https://youshengithub.github.io/SOPA-Code/paper.pdf)**

</div>

---

## 方法简介

GraphMAE 这类自监督图嵌入模型直接从图本身学习。这也让它变得脆弱：只要污染图结构——
不用碰标签——建立在其嵌入之上的所有下游任务都会受损。

SOPA 就是这么做的，而且把投毒放在**两个层级**上优化：

| 层级 | 做什么 | 怎么做 |
| --- | --- | --- |
| **上层：攻击** | 扰动节点属性、边与特征 | 节点/特征扰动走梯度下降，边扰动走遗传算法 |
| **下层：模型训练** | 在脏图上重新训练受害模型 | 上下两层交替进行，直到双方都稳定 |

让搜索高效的是**敏感度**：SOPA 先量化每个节点、每条边、每个特征维度对受害模型的实际影响，
再据此决定扰动该花在哪里。

<p align="center">
  <img src="docs/figures/fig1_bilevel.png" alt="双层结构" width="880">
</p>

<p align="center"><em>
图 1　攻击的整体设计。SOPA 攻击与模型训练交替进行，直到两层都达到稳定。
</em></p>

## 攻击框架

一次迭代分五个阶段：用当前边扰动集构造脏图 → 送入受害编码器 → 计算特征敏感度与适应度 →
计算节点敏感度 → 计算边敏感度并用选择/变异/交叉进化边集。

<p align="center">
  <img src="docs/figures/fig2_framework.png" alt="SOPA 框架" width="960">
</p>

<p align="center"><em>
图 2　SOPA 框架。阶段 1 构造脏图，阶段 2 运行受害模型，阶段 3 评估特征敏感度与适应度，
阶段 4 计算节点敏感度，阶段 5 用遗传算法更新边扰动集。
</em></p>

## 主要结果

随着被扰动的边比例上升，下游分类器精度单调下降；逃逸（evasion）变体从更高的起点出发，
但下降趋势一致。

<p align="center">
  <img src="docs/figures/fig8a_cora.png" alt="Cora" width="420">
  <img src="docs/figures/fig8b_citeseer.png" alt="Citeseer" width="420">
</p>

<p align="center"><em>
图 8　SOPA 在不同攻击强度下的表现。(a) Cora，(b) Citeseer。
ACCP 为投毒精度，ACCE 为逃逸精度；两者都随扰动比例上升而下降。
</em></p>

## 安装

依赖由 [uv](https://docs.astral.sh/uv/) 管理。

```bash
git clone https://github.com/youshengithub/SOPA-Code.git
cd SOPA-Code
uv sync
```

`uv sync` 会按 `pyproject.toml` 中声明的 CUDA 11.8 源安装 PyTorch，`dgl` 则来自 PyPI
（即 **CPU 版**）。需要 GPU 运行时，按 DGL 官方方式补装对应 wheel：

```bash
uv pip install -f https://data.dgl.ai/wheels/cu118/repo.html "dgl==1.1.2+cu118"
```

注意：重新执行 `uv sync` 后需要再次补装。

## 快速开始

```bash
# CPU，开箱即用
uv run python attack.py --dataset cora --device cpu --iters 1 --output results/cora

# GPU（先按上面的命令装好 CUDA 版 DGL）
uv run python attack.py --dataset cora --device cuda:0 --iters 2 --output results/cora
```

`attack.py` 会从 `data.yaml` 里挑出该数据集的 SOPA 任务，叠加 `configs.yml` 的调优超参，
再跑双层循环。常用参数：

| 参数 | 含义 |
| --- | --- |
| `--dataset` | `data.yaml` 中的数据集名：`cora`、`citeseer`、`pubmed` … |
| `--iters` | 双层迭代次数 `N` |
| `--delta` / `--beta` | 删除 / 新增边的比例 |
| `--max-epoch` / `--max-epoch-f` | 受害模型 / 下游分类器的训练轮数 |
| `--num-iters` / `--num-particle` | 遗传算法的迭代次数与种群规模 |
| `--device` | `cpu` 或 `cuda:0` |

### 输出

全部写在 `--output` 目录下：

| 文件 | 内容 |
| --- | --- |
| `summary.json` | GTL 与精度的变化曲线、最终指标、耗时 |
| `trajectory.csv` | 同样内容的表格形式 |
| `run_config.json` | 本次运行实际使用的配置 |
| `run.log` | 完整日志 |

## 代码结构

核心实现即论文发布版本，`attack.py` 只是在外面包的一层驱动。

```
attack.py                 驱动：选任务、跑双层循环、写结果
attacker.py               攻击本体：敏感度计算、脏图构造、遗传算法主循环
attack_method/
├── GA.py                 遗传算法（选择、变异、交叉）
└── pso.py                用于确定扰动规模的粒子群
graphmae/                 受害模型（GraphMAE：数据集、模型、评测）
configs.yml               各数据集的调优超参
data.yaml                 各数据集与基线的任务定义
```

## 复现记录

在 2×RTX 4090 D 上验证，环境为 `uv` 0.13.10、`torch 2.0.1+cu118`、CPU 版 `dgl 1.1.2`，
Cora 数据集、一次双层迭代：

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

只删掉 1% 的边、跑一次迭代，下游分类器就从 **82.22%** 掉到 **69.26%**，
GTL 从 0.4267 降到 0.1640（GTL 越低说明投毒越"可信"，见论文）。

> 这是验证流程可用的冒烟实验，不是论文的正式评测协议——论文用的是
> `configs.yml` 里的调优轮数（Cora 为 1500），且跑多轮双层迭代。

## 引用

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

## 伦理声明

本代码面向**安全研究**：量化自监督图嵌入的脆弱程度，并据此设计更稳健的防御。
请勿用于未获授权的系统。

---

English documentation: [README.md](README.md)。
