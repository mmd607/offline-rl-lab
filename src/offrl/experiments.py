"""The benchmark behind the README. 5 seeds per configuration; seed s trains on its own dataset drawn with seed s.

    main   5 agents x 6 datasets of 10,000 transitions
    size   5 agents on the medium dataset with 1k .. 100k transitions
    knobs  each method's conservatism knob on the medium dataset: CQL alpha, BCQ threshold, IQL expectile tau
"""
from __future__ import annotations

import time

import torch

from .mdp import A, MDP, behaviour_policies, evaluate_policy, optimal, score
from .train import fit, make_dataset, normalised

STAGES = ["main", "size", "knobs"]
AGENTS = ["BC", "DQN", "BCQ", "CQL", "IQL"]


def dataset_policies():
    b = behaviour_policies()
    _, greedy = optimal()
    onehot = torch.nn.functional.one_hot(greedy, A).double()
    medium = 0.5 * onehot + 0.5 * b["random"]
    return {
        "random": [b["random"]],
        "risky": [b["risky"]],
        "medium": [medium],
        "expert": [b["expert"]],
        "expert, no noise": [b["expert, no noise"]],
        "random + expert": [b["random"], b["expert"]],
    }


def behaviour_score(pols):
    """Exact normalised score of the policy that generated a dataset (mixtures: mean of the parts' values)."""
    return sum(normalised(score(evaluate_policy(p))) for p in pols) / len(pols)


def run(quick=False, device=None, log=print, only=None):
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    S = 2 if quick else 5
    steps = 500 if quick else 20_000
    N = 2_000 if quick else 10_000
    pols = dataset_policies()
    res = dict(config=dict(device=dev, seeds=S, steps=steps, transitions=N, quick=quick), seconds={},
               behaviour={k: behaviour_score(v) for k, v in pols.items()},
               optimal_J=score(optimal()[0]))

    def ds(name, n):
        return [make_dataset(pols[name], n, s) for s in range(S)]

    for stage in only or STAGES:
        t0 = time.time()
        log(f"== {stage}")
        if stage == "main":
            out = {}
            for dname in pols:
                log(f" dataset {dname} (behaviour score {res['behaviour'][dname]:.1f})")
                data = ds(dname, N)
                out[dname] = {a: fit(a, data, steps, device=dev, log=log) for a in AGENTS}
            res["main"] = out
        elif stage == "size":
            sizes = [500, 2_000] if quick else [1_000, 3_000, 10_000, 30_000, 100_000]
            out = {}
            for n in sizes:
                log(f" medium, {n} transitions")
                data = ds("medium", n)
                out[str(n)] = {a: fit(a, data, steps, device=dev, n_evals=1, log=log) for a in AGENTS}
            res["size"] = out
        elif stage == "knobs":
            data = ds("medium", N)
            grid = {"CQL": ("alpha", [0.0, 0.1, 0.3, 1.0, 3.0, 10.0]),
                    "BCQ": ("threshold", [0.0, 0.1, 0.3, 0.6, 0.9]),
                    "IQL": ("tau", [0.5, 0.7, 0.9, 0.97])}
            if quick:
                grid = {k: (p, v[:2]) for k, (p, v) in grid.items()}
            res["knobs"] = {a: {str(v): fit(a, data, steps, device=dev, n_evals=1, log=log, **{p: v}) for v in vals}
                            for a, (p, vals) in grid.items()}
        res["seconds"][stage] = time.time() - t0
    res["total_seconds"] = sum(res["seconds"].values())
    return res
