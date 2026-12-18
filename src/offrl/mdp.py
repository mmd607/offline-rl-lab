"""A stochastic gridworld whose dynamics are known exactly, so every policy can be evaluated exactly.

    . . . . . . . . . . . .
    . . . . . . . . . . . .
    . . . # # # # # # . . .
    . . . . . . . . # . . .
    . . . . . . . . # . . .
    . . . . . . . . . . . .
    . . . . . . . . . . . .
    S L L L L L L L L L L G

Four actions (up, down, left, right). With probability 0.2 the agent slips and a uniformly random action is executed
instead. Walls (#) and the border block movement. Entering the goal G gives +1 and entering lava L gives -1; both end
the episode. Discount 0.95. Episodes start in a uniformly random cell of the left column.

The shortest route runs along the lava, where one slip is fatal; the optimal policy keeps a row or two away from it.
Because P(s'|s, a) and r(s, a) are explicit tensors, V^pi = (I - gamma P_pi)^-1 r_pi is solved exactly for any
policy, and value iteration gives the exact optimum.
"""
from __future__ import annotations

import torch

LAYOUT = [
    "............",
    "............",
    "...######...",
    "........#...",
    "........#...",
    "............",
    "............",
    "SLLLLLLLLLLG",
]
H, W = len(LAYOUT), len(LAYOUT[0])
GAMMA, SLIP = 0.95, 0.2
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]          # up, down, left, right
A = 4


def _build():
    cells = [(r, c) for r in range(H) for c in range(W) if LAYOUT[r][c] != "#"]
    idx = {rc: i for i, rc in enumerate(cells)}
    n = len(cells)
    P = torch.zeros(n, A, n, dtype=torch.float64)
    R = torch.zeros(n, A, dtype=torch.float64)
    terminal = torch.tensor([LAYOUT[r][c] in "LG" for r, c in cells])
    reward_in = torch.tensor([{"G": 1.0, "L": -1.0}.get(LAYOUT[r][c], 0.0) for r, c in cells], dtype=torch.float64)
    for s, (r, c) in enumerate(cells):
        if terminal[s]:
            P[s, :, s] = 1.0                         # absorbing, no further reward
            continue
        for a in range(A):
            for b in range(A):
                p = (1 - SLIP) * (a == b) + SLIP / A
                dr, dc = MOVES[b]
                r2, c2 = r + dr, c + dc
                if not (0 <= r2 < H and 0 <= c2 < W) or LAYOUT[r2][c2] == "#":
                    r2, c2 = r, c
                s2 = idx[(r2, c2)]
                P[s, a, s2] += p
                R[s, a] += p * reward_in[s2]
    starts = torch.tensor([idx[(r, 0)] for r in range(H) if (r, 0) in idx and LAYOUT[r][0] not in "LG#"])
    coords = torch.tensor(cells, dtype=torch.float32)
    feats = torch.stack([coords[:, 0] / (H - 1), coords[:, 1] / (W - 1)], -1) * 2 - 1      # (row, col) in [-1, 1]
    return dict(n=n, cells=cells, P=P, R=R, terminal=terminal, starts=starts, feats=feats)


MDP = _build()


def evaluate_policy(pi):
    """Exact V^pi for a stochastic policy pi of shape (n, A) (or greedy actions of shape (n,))."""
    if pi.dim() == 1:
        pi = torch.nn.functional.one_hot(pi.long(), A).double()
    pi = pi.double()
    P_pi = torch.einsum("sa,sat->st", pi, MDP["P"])
    r_pi = (pi * MDP["R"]).sum(-1)
    return torch.linalg.solve(torch.eye(MDP["n"], dtype=torch.float64) - GAMMA * P_pi, r_pi)


def q_from_v(V):
    return MDP["R"] + GAMMA * MDP["P"] @ V


def value_iteration(tol=1e-12):
    V = torch.zeros(MDP["n"], dtype=torch.float64)
    while True:
        V2 = q_from_v(V).max(-1).values
        if (V2 - V).abs().max() < tol:
            return V2
        V = V2


def score(V):
    """Mean value over the start states."""
    return V[MDP["starts"]].mean().item()


def optimal():
    V = value_iteration()
    return V, q_from_v(V).argmax(-1)


def collect(pi, n_transitions, seed, horizon=50):
    """Roll out a stochastic policy pi (n, A) from random start states, episodes truncated at `horizon` steps.
    Returns (s, a, r, s2, done) index tensors; `done` marks true terminations only."""
    g = torch.Generator().manual_seed(seed)
    S, Aa, Rr, S2, D = [], [], [], [], []
    P, term, starts = MDP["P"], MDP["terminal"], MDP["starts"]
    s, t = starts[torch.randint(len(starts), (), generator=g)].item(), 0
    for _ in range(n_transitions):
        a = torch.multinomial(pi[s].double(), 1, generator=g).item()
        s2 = torch.multinomial(P[s, a], 1, generator=g).item()
        r2, c2 = MDP["cells"][s2]
        r = {"G": 1.0, "L": -1.0}.get(LAYOUT[r2][c2], 0.0)
        S.append(s); Aa.append(a); Rr.append(r); S2.append(s2); D.append(bool(term[s2]))
        t += 1
        if term[s2] or t >= horizon:
            s, t = starts[torch.randint(len(starts), (), generator=g)].item(), 0
        else:
            s = s2
    return (torch.tensor(S), torch.tensor(Aa), torch.tensor(Rr), torch.tensor(S2), torch.tensor(D))


def behaviour_policies():
    """The data-collecting policies (each (n, A))."""
    _, greedy = optimal()
    onehot = torch.nn.functional.one_hot(greedy, A).double()
    uniform = torch.full((MDP["n"], A), 1 / A, dtype=torch.float64)
    # "risky": the shortest route, hugging the lava: go down to the row above the lava, then right
    risky = torch.zeros(MDP["n"], dtype=torch.long)
    for s, (r, c) in enumerate(MDP["cells"]):
        risky[s] = 1 if r < H - 2 else 3
    risky = torch.nn.functional.one_hot(risky, A).double()
    return {
        "random": uniform,
        "risky": 0.9 * risky + 0.1 * uniform,
        "expert": 0.9 * onehot + 0.1 * uniform,
        "expert, no noise": onehot,
    }
