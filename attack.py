#!/usr/bin/env python3
"""SOPA batch driver.

A thin command-line shell around :class:`attacker.attacker`, the implementation
released with the paper.  It picks the SOPA task configuration of a dataset from
``data.yaml``, merges the tuned hyper-parameters of ``configs.yml``, and runs the
bilevel attack loop.

Example
-------
    uv run python attack.py --dataset cora --device cuda:0 --iters 2 --output results/cora
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import sys
import time

import numpy as np
import torch
import yaml

from attacker import attacker as SopaAttacker

#: Method tag of SOPA in ``data.yaml``.
SOPA_METHOD = "sat_attack"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SOPA: sensitivity-oriented poisoning attack on self-supervised graph embedding models",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    data = parser.add_argument_group("data")
    data.add_argument("--dataset", default="cora", help="dataset name as in data.yaml")
    data.add_argument("--config", default="configs.yml", help="tuned hyper-parameters per dataset")
    data.add_argument("--tasks", default="data.yaml", help="task definitions")
    data.add_argument("--output", default="results/run", help="output directory")

    attack = parser.add_argument_group("attack")
    attack.add_argument("--device", default="cuda:0")
    attack.add_argument("--iters", type=int, default=None, help="bilevel iterations N")
    attack.add_argument("--max-epoch", type=int, default=None, help="epochs for the victim model")
    attack.add_argument("--max-epoch-f", type=int, default=None, help="epochs for the downstream classifier")
    attack.add_argument("--delta", type=float, default=None, help="fraction of edges to delete")
    attack.add_argument("--beta", type=float, default=None, help="fraction of edges to insert")
    attack.add_argument("--num-iters", type=int, default=None, help="GA iterations per bilevel step")
    attack.add_argument("--num-particle", type=int, default=None, help="GA population size")
    attack.add_argument("--seed", type=int, default=0)

    return parser.parse_args()


def _ci_get(mapping: dict, key: str):
    """Case-insensitive lookup for dataset keys."""
    if key in mapping:
        return mapping[key]
    lowered = key.lower()
    for name, value in mapping.items():
        if str(name).lower() == lowered:
            return value
    return None


def build_task(args: argparse.Namespace) -> dict:
    with open(args.tasks, "r", encoding="utf-8") as handle:
        tasks = yaml.safe_load(handle)

    entries = [t for t in tasks if str(t.get("dataset_name", "")).lower() == args.dataset.lower()]
    if not entries:
        available = sorted({str(t.get("dataset_name")) for t in tasks})
        raise SystemExit(f"dataset {args.dataset!r} not found in {args.tasks}; available: {available}")

    sopa = [t for t in entries if t.get("method") == SOPA_METHOD]
    task = dict((sopa or entries)[0])

    with open(args.config, "r", encoding="utf-8") as handle:
        tuned = _ci_get(yaml.safe_load(handle) or {}, args.dataset) or {}
    task.update(tuned)

    task["device"] = args.device
    if args.iters is not None:
        task["N"] = args.iters
    if args.max_epoch is not None:
        task["max_epoch"] = args.max_epoch
    if args.max_epoch_f is not None:
        task["max_epoch_f"] = args.max_epoch_f
    if args.delta is not None:
        task["delta"] = args.delta
    if args.beta is not None:
        task["beta"] = args.beta
    if args.num_iters is not None:
        task["num_iters"] = args.num_iters
    if args.num_particle is not None:
        task["num_particle"] = args.num_particle
    task["seeds"] = [args.seed]
    task["write_tensorboard"] = False
    return task


def main() -> int:
    args = parse_args()

    output_dir = os.path.abspath(args.output)
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "run.log")

    # graphmae.utils calls logging.basicConfig on import, so basicConfig here
    # would be a no-op; configure the logger explicitly instead.
    log = logging.getLogger("sopa")
    log.setLevel(logging.INFO)
    log.propagate = False  # graphmae already attached a root handler
    log.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(message)s")
    for handler in (logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        handler.setFormatter(formatter)
        log.addHandler(handler)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    task = build_task(args)
    log.info("dataset    : %s", task["dataset_name"])
    log.info("device     : %s", task["device"])
    log.info("bilevel    : N=%s, delta=%.3f, beta=%.3f, GA iters=%s, particles=%s",
             task["N"], task["delta"], task.get("beta", 0.0), task["num_iters"], task["num_particle"])
    log.info("training   : max_epoch=%s, max_epoch_f=%s", task["max_epoch"], task["max_epoch_f"])

    started = time.time()
    model = SopaAttacker(None)
    model.init_parameters(task)
    model.attack_train_loop()
    elapsed = time.time() - started

    # ``sce`` is the MAE test loss of the victim model on the dirty graph (GTL);
    # ``classify_loss`` alternates ACC before / after each GA step, and holds one
    # final entry after the loop.
    gt_loss = [float(x) for x in model.sce]
    accuracy = [float(x) for x in model.classify_loss]

    summary = {
        "dataset": task["dataset_name"],
        "device": str(task["device"]),
        "bilevel_iters": int(task["N"]),
        "delta": float(task["delta"]),
        "beta": float(task.get("beta", 0.0)),
        "max_epoch": int(task["max_epoch"]),
        "max_epoch_f": int(task["max_epoch_f"]),
        "gt_loss": gt_loss,
        "accuracy": accuracy,
        "attack_loss": [float(x) for x in model.attack_loss],
        "gt_loss_final": gt_loss[-1] if gt_loss else None,
        "accuracy_before": accuracy[0] if accuracy else None,
        "accuracy_final": accuracy[-1] if accuracy else None,
        "wall_clock_seconds": round(elapsed, 1),
    }

    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    with open(os.path.join(output_dir, "run_config.json"), "w", encoding="utf-8") as handle:
        json.dump({k: (v if isinstance(v, (int, float, str, bool, list, type(None))) else str(v))
                   for k, v in task.items()}, handle, indent=2, ensure_ascii=False)

    with open(os.path.join(output_dir, "trajectory.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step", "gt_loss", "accuracy"])
        for index, value in enumerate(gt_loss):
            writer.writerow([index, value, ""])
        for index, value in enumerate(accuracy):
            writer.writerow([f"{index / 2:.1f}", "", value])

    log.info("GTL   : %s", ", ".join(f"{v:.4f}" for v in gt_loss))
    log.info("ACC   : %s", ", ".join(f"{v:.4f}" for v in accuracy))
    log.info("done in %.1fs; results written to %s", elapsed, output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
