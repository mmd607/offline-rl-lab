"""Training on fixed datasets with exact evaluation of every learned policy."""
from __future__ import annotations

import time

import torch

from .agents import AGENTS
from .mdp import A, MDP, collect, evaluate_policy, optimal, score

J_RANDOM = None


def normalised(J):
    """100 = optimal policy, 0 = uniformly random policy (the D4RL convention)."""
    global J_RANDOM
    if J_RANDOM is None:
        J_RANDOM = score(evaluate_policy(torch.full((MDP["n"], A), 1 / A)))
    return 100 * (J - J_RANDOM) / (score(optimal()[0]) - J_RANDOM)


def make_dataset(policies, n, seed):
    """`policies` is a list of (n, A) behaviour policies sharing the n transitions equally (a mixture dataset)."""
    parts = [collect(pi, n // len(policies), seed * 1000 + k) for k, pi in enumerate(policies)]
    return tuple(torch.cat([p[i] for p in parts]) for i in range(5))


@torch.no_grad()
def exact_eval(agent, S, device):
    """Greedy policy of every seed in every state -> exact value from the start states, and the critic's
    estimate Q(s, pi(s)) against the exact V^pi(s) on the start states (the true overestimation)."""
    x = MDP["feats"].to(device).expand(S, -1, -1)
    act = agent.policy(x)
    q = agent.q_of(x, act)
    out = []
    for s in range(S):
        V = evaluate_policy(act[s].cpu())
        st = MDP["starts"]
        o = dict(J=score(V), score=normalised(score(V)))
        if q is not None:
            o["bias"] = (q[s].cpu().double()[st] - V[st]).mean().item()
        out.append(o)
    return out


def fit(name, datasets, steps=20_000, batch=256, device="cpu", n_evals=20, seed=0, log=None, **kw):
    """Train S seeds of one agent, seed s on datasets[s]. Returns the learning curve and final exact scores."""
    torch.manual_seed(seed)
    dev = torch.device(device)
    S = len(datasets)
    feats = MDP["feats"].to(dev)
    s_, a_, r_, s2_, d_ = (torch.stack([d[i] for d in datasets]).to(dev) for i in range(5))
    X, X2 = feats[s_], feats[s2_]
    r_, d_ = r_.float(), d_.float()
    with dev:
        agent = AGENTS[name](S, 2, A, **kw)
    N = s_.shape[1]
    ar = torch.arange(S, device=dev)[:, None]
    gen = torch.Generator(device=dev).manual_seed(seed + 1)
    every = max(1, steps // n_evals)
    curve, t0 = [], time.time()
    for step in range(1, steps + 1):
        i = torch.randint(0, N, (S, batch), device=dev, generator=gen)
        agent.update((X[ar, i], a_[ar, i], r_[ar, i], X2[ar, i], d_[ar, i]))
        if step % every == 0:
            ev = exact_eval(agent, S, dev)
            curve.append(dict(step=step, score=[e["score"] for e in ev],
                              bias=[e.get("bias") for e in ev]))
    final = exact_eval(agent, S, dev)
    if log:
        sc = [e["score"] for e in final]
        log(f"  {name:4s} {str(kw):22s} score {sum(sc) / S:7.1f} (seeds {min(sc):.1f}..{max(sc):.1f})"
            + (f"  bias {sum(e['bias'] for e in final) / S:+.3f}" if "bias" in final[0] else "")
            + f"  ({time.time() - t0:.0f}s)")
    return dict(curve=curve, final=final, seconds=time.time() - t0)
