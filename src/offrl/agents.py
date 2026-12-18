"""Offline RL agents for discrete actions, written from scratch. Each trains S independent seeds at once (seed-batched
networks: one batched matrix multiply per layer; losses are summed over seeds, so seeds stay independent).

BC    behaviour cloning: maximum likelihood on the dataset actions
DQN   double DQN on the fixed dataset, the naive baseline
BCQ   discrete BCQ (Fujimoto et al. 2019): Q-learning whose max only ranges over actions with
      pi_bc(a|s) / max_a' pi_bc(a'|s) >= threshold (threshold 0 is DQN, 1 is the behaviour policy's mode)
CQL   DQN plus alpha * (logsumexp_a Q(s, a) - Q(s, a_data)), which pushes down unseen actions (Kumar et al. 2020)
IQL   implicit Q-learning (Kostrikov et al. 2021): V is an upper expectile (tau) of Q over dataset actions, so no
      unseen action is ever queried; the policy is extracted by advantage-weighted behaviour cloning
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mdp import GAMMA


class BLinear(nn.Module):
    """S independent linear layers (PyTorch's default nn.Linear initialisation for each)."""

    def __init__(self, S, i, o):
        super().__init__()
        bound = 1 / math.sqrt(i)
        self.w = nn.Parameter(torch.empty(S, i, o).uniform_(-bound, bound))
        self.b = nn.Parameter(torch.empty(S, 1, o).uniform_(-bound, bound))

    def forward(self, x):
        return torch.baddbmm(self.b, x, self.w)


def bmlp(S, i, o, hidden=(256, 256)):
    layers, d = [], i
    for h in hidden:
        layers += [BLinear(S, d, h), nn.ReLU()]
        d = h
    return nn.Sequential(*layers, BLinear(S, d, o))


def _soft(target, src, tau=0.005):
    with torch.no_grad():
        torch._foreach_lerp_(list(target.parameters()), list(src.parameters()), tau)


def _pick(q, a):
    return q.gather(-1, a[..., None]).squeeze(-1)


class Agent:
    """Interface: update(batch) with batch = (x, a, r, x2, done), each (S, B, ...); policy(x) -> greedy actions;
    q_of(x, a) -> the critic's estimate (None for BC)."""
    lr = 3e-4

    def opt(self, *mods):
        return torch.optim.Adam([p for m in mods for p in m.parameters()], self.lr)

    def q_of(self, x, a):
        return None


class BC(Agent):
    def __init__(self, S, od, na):
        self.pi = bmlp(S, od, na)
        self.o = self.opt(self.pi)

    def update(self, b):
        x, a = b[0], b[1]
        loss = F.cross_entropy(self.pi(x).transpose(1, 2), a, reduction="none").mean(-1).sum()
        self.o.zero_grad(); loss.backward(); self.o.step()

    def policy(self, x):
        return self.pi(x).argmax(-1)


class DQN(Agent):
    def __init__(self, S, od, na, cql_alpha=0.0):
        self.q = bmlp(S, od, na)
        self.qt = copy.deepcopy(self.q)
        self.o = self.opt(self.q)
        self.alpha = cql_alpha

    def next_action(self, x2):
        return self.q(x2).argmax(-1)                          # double DQN: online net picks, target net evaluates

    def update(self, b):
        x, a, r, x2, d = b
        with torch.no_grad():
            y = r + GAMMA * (1 - d) * _pick(self.qt(x2), self.next_action(x2))
        qa = self.q(x)
        loss = ((_pick(qa, a) - y) ** 2).mean(-1)
        if self.alpha:
            loss = loss + self.alpha * (torch.logsumexp(qa, -1) - _pick(qa, a)).mean(-1)
        self.o.zero_grad(); loss.sum().backward(); self.o.step()
        _soft(self.qt, self.q)

    def policy(self, x):
        return self.q(x).argmax(-1)

    def q_of(self, x, a):
        return _pick(self.q(x), a)


class CQL(DQN):
    def __init__(self, S, od, na, alpha=1.0):
        super().__init__(S, od, na, cql_alpha=alpha)


class BCQ(DQN):
    def __init__(self, S, od, na, threshold=0.3):
        super().__init__(S, od, na)
        self.g = bmlp(S, od, na)
        self.og = self.opt(self.g)
        self.th = threshold

    def _allowed_argmax(self, x):
        with torch.no_grad():
            p = self.g(x).softmax(-1)
            ok = p / p.max(-1, keepdim=True).values >= self.th
        return self.q(x).masked_fill(~ok, -1e9).argmax(-1)

    def next_action(self, x2):
        return self._allowed_argmax(x2)

    def update(self, b):
        x, a = b[0], b[1]
        lg = F.cross_entropy(self.g(x).transpose(1, 2), a, reduction="none").mean(-1).sum()
        self.og.zero_grad(); lg.backward(); self.og.step()
        super().update(b)

    def policy(self, x):
        return self._allowed_argmax(x)


class IQL(Agent):
    def __init__(self, S, od, na, tau=0.7, beta=3.0):
        self.q = nn.ModuleList([bmlp(S, od, na), bmlp(S, od, na)])
        self.qt = copy.deepcopy(self.q)
        self.v = bmlp(S, od, 1)
        self.pi = bmlp(S, od, na)
        self.oq, self.ov, self.op = self.opt(self.q), self.opt(self.v), self.opt(self.pi)
        self.tau, self.beta = tau, beta

    def update(self, b):
        x, a, r, x2, d = b
        with torch.no_grad():
            qt = torch.min(_pick(self.qt[0](x), a), _pick(self.qt[1](x), a))
        v = self.v(x).squeeze(-1)
        u = qt - v
        lv = (torch.abs(self.tau - (u < 0).float()) * u ** 2).mean(-1).sum()            # expectile regression
        self.ov.zero_grad(); lv.backward(); self.ov.step()
        with torch.no_grad():
            y = r + GAMMA * (1 - d) * self.v(x2).squeeze(-1)
        lq = sum(((_pick(q(x), a) - y) ** 2).mean(-1) for q in self.q).sum()
        self.oq.zero_grad(); lq.backward(); self.oq.step()
        with torch.no_grad():
            w = torch.exp(self.beta * (qt - v.detach())).clamp(max=100.0)
        lp = (w * F.cross_entropy(self.pi(x).transpose(1, 2), a, reduction="none")).mean(-1).sum()
        self.op.zero_grad(); lp.backward(); self.op.step()
        _soft(self.qt, self.q)

    def policy(self, x):
        return self.pi(x).argmax(-1)

    def q_of(self, x, a):
        return torch.min(_pick(self.q[0](x), a), _pick(self.q[1](x), a))


AGENTS = {"BC": BC, "DQN": DQN, "BCQ": BCQ, "CQL": CQL, "IQL": IQL}
