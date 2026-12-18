"""`python -m offrl benchmark [--quick] [--only STAGE ...]` writes docs/results.json and docs/benchmark.png."""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .experiments import AGENTS, STAGES, run  # noqa: E402

COL = {"BC": "#6b7280", "DQN": "#dc2626", "BCQ": "#ea580c", "CQL": "#2563eb", "IQL": "#16a34a"}


def _scores(r):
    return np.array([e["score"] for e in r["final"]])


def _bias(r):
    return np.array([e["bias"] for e in r["final"]]) if "bias" in r["final"][0] else None


def plot(res, path):
    fig, axs = plt.subplots(2, 3, figsize=(18, 10))
    if "main" in res:
        m = res["main"]
        dsets = list(m)
        x = np.arange(len(dsets))
        w = 0.16
        ax = axs[0, 0]
        for k, a in enumerate(AGENTS):
            s = [_scores(m[d][a]) for d in dsets]
            ax.bar(x + (k - 2) * w, [v.mean() for v in s], w, color=COL[a], label=a,
                   yerr=[[v.mean() - v.min() for v in s], [v.max() - v.mean() for v in s]], capsize=2,
                   error_kw=dict(lw=0.8))
        ax.scatter(x, [res["behaviour"][d] for d in dsets], marker="_", s=900, color="k", zorder=5,
                   label="policy that collected the data")
        ax.axhline(100, color="k", ls=":", lw=0.8)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x, [d.replace(" + ", "\n+ ").replace(", ", ",\n") for d in dsets], fontsize=9)
        ax.set(ylabel="normalised score (100 = optimal, 0 = random)", title="(a) Exact score of each learned policy")
        ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))

        ax = axs[0, 1]
        for k, a in enumerate(AGENTS[1:]):
            b = [_bias(m[d][a]) for d in dsets]
            ax.bar(x + (k - 1.5) * w, [v.mean() for v in b], w, color=COL[a], label=a)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_yscale("symlog", linthresh=0.1)
        ax.set_ylim(top=300)
        ax.set_xticks(x, [d.replace(" + ", "\n+ ").replace(", ", ",\n") for d in dsets], fontsize=9)
        ax.set(ylabel="Q(s, π(s)) − exact V^π(s), start states",
               title="(b) Critic error: positive = overestimation")
        ax.legend(fontsize=8)

        ax = axs[0, 2]
        d = "medium"
        for a in AGENTS:
            c = m[d][a]["curve"]
            st = np.array([p["step"] for p in c])
            sc = np.array([p["score"] for p in c])
            ax.plot(st, sc.mean(1), color=COL[a], label=a)
            ax.fill_between(st, sc.min(1), sc.max(1), color=COL[a], alpha=0.15, lw=0)
        ax.axhline(res["behaviour"][d], color="k", ls="--", lw=1, label="data-collecting policy")
        ax.set(xlabel="gradient steps", ylabel="normalised score", title="(c) Training on the medium dataset")
        ax.legend(fontsize=8)
    if "size" in res:
        ax = axs[1, 0]
        sz = res["size"]
        ns = sorted(sz, key=int)
        for a in AGENTS:
            s = np.array([_scores(sz[n][a]) for n in ns])
            ax.plot([int(n) for n in ns], s.mean(1), "o-", color=COL[a], label=a)
            ax.fill_between([int(n) for n in ns], s.min(1), s.max(1), color=COL[a], alpha=0.15, lw=0)
        if "behaviour" in res:
            ax.axhline(res["behaviour"]["medium"], color="k", ls="--", lw=1, label="data-collecting policy")
        ax.set(xscale="log", xlabel="transitions in the medium dataset", ylabel="normalised score",
               title="(d) How much data is needed")
        ax.legend(fontsize=8)
    if "knobs" in res:
        kn = res["knobs"]
        ax = axs[1, 1]
        al = sorted(kn["CQL"], key=float)
        s = np.array([_scores(kn["CQL"][v]) for v in al])
        b = np.array([_bias(kn["CQL"][v]) for v in al])
        xs = np.arange(len(al))
        ax.plot(xs, s.mean(1), "o-", color=COL["CQL"], label="score")
        ax.fill_between(xs, s.min(1), s.max(1), color=COL["CQL"], alpha=0.15, lw=0)
        ax.set_xticks(xs, [f"α={v}" for v in al])
        ax.set(ylabel="normalised score", title="(e) CQL: the strength α of the penalty")
        ax2 = ax.twinx()
        ax2.plot(xs, b.mean(1), "s--", color="#7c3aed", label="critic error")
        ax2.axhline(0, color="#7c3aed", lw=0.6)
        ax2.set_ylabel("critic error Q − V^π", color="#7c3aed")
        ax.legend(loc="upper left", fontsize=8); ax2.legend(loc="upper right", fontsize=8)
        ax = axs[1, 2]
        pos, ticks, labels = 0.0, [], []
        for a, p in [("BCQ", "threshold"), ("IQL", "τ")]:
            for v in sorted(kn[a], key=float):
                s = _scores(kn[a][v])
                ax.bar(pos, s.mean(), color=COL[a], yerr=[[s.mean() - s.min()], [s.max() - s.mean()]], capsize=2)
                ticks.append(pos)
                labels.append(f"{a}\n{v}")
                pos += 1
            pos += 0.5
        ax.set_xticks(ticks, labels, fontsize=8)
        if "behaviour" in res:
            ax.axhline(res["behaviour"]["medium"], color="k", ls="--", lw=1, label="data-collecting policy")
        ax.set(ylabel="normalised score", title="(f) BCQ threshold and IQL expectile τ (medium dataset)",
               xlabel="BCQ: threshold                    IQL: expectile τ")
        ax.legend(fontsize=8)
    c = res["config"]
    fig.suptitle(f"Offline RL on a stochastic gridworld, every policy scored exactly "
                 f"({c['seeds']} seeds, {c['transitions']:,} transitions, {c['steps']:,} gradient steps)", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="offrl")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("benchmark")
    b.add_argument("--quick", action="store_true")
    b.add_argument("--out", default="docs")
    b.add_argument("--only", nargs="+", choices=STAGES)
    a = ap.parse_args(argv)
    res = run(quick=a.quick, only=a.only)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "results.json")
    if a.only and os.path.exists(path):
        old = json.load(open(path))
        old.setdefault("seconds", {}).update(res["seconds"])
        for k in res:
            if k not in ("config", "seconds", "total_seconds"):
                old[k] = res[k]
        old["total_seconds"] = sum(old["seconds"].values())
        res = old
    with open(path, "w") as f:
        json.dump(res, f)
    plot(res, os.path.join(a.out, "benchmark.png"))
    print(f"total {res['total_seconds']:.0f}s")
    return 0
