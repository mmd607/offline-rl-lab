import torch

from offrl import agents
from offrl.mdp import A, GAMMA, MDP, behaviour_policies, collect, evaluate_policy, optimal, q_from_v, score
from offrl.train import exact_eval, fit, make_dataset, normalised


def test_transition_matrix_is_stochastic_and_terminals_absorb():
    P = MDP["P"]
    assert torch.allclose(P.sum(-1), torch.ones(MDP["n"], A, dtype=torch.float64))
    for s in torch.nonzero(MDP["terminal"]).flatten():
        assert P[s, :, s].eq(1).all() and MDP["R"][s].eq(0).all()


def test_exact_evaluation_matches_monte_carlo():
    pi = behaviour_policies()["expert"]
    V = evaluate_policy(pi)
    s, a, r, s2, d = collect(pi, 60_000, seed=0, horizon=400)
    # discounted return of each episode from its start state
    G, starts, ep, t, disc, s0 = [], [], 0.0, 0, 1.0, s[0].item()
    for i in range(len(s)):
        ep += disc * r[i].item()
        disc *= GAMMA
        if d[i] or (i + 1 < len(s) and s[i + 1].item() != s2[i].item()):
            G.append(ep); starts.append(s0)
            ep, disc = 0.0, 1.0
            if i + 1 < len(s):
                s0 = s[i + 1].item()
    G, starts = torch.tensor(G), torch.tensor(starts)
    mc = torch.stack([G[starts == st].mean() for st in MDP["starts"]]).mean()
    assert abs(mc.item() - score(V)) < 0.02


def test_value_iteration_is_optimal():
    V, greedy = optimal()
    assert torch.allclose(evaluate_policy(greedy), V, atol=1e-9)
    assert torch.allclose(q_from_v(V).max(-1).values, V, atol=1e-9)                   # Bellman optimality
    for pi in behaviour_policies().values():
        assert (evaluate_policy(pi) <= V + 1e-9).all()


def test_normalised_score_endpoints():
    V, greedy = optimal()
    assert abs(normalised(score(V)) - 100) < 1e-9
    assert abs(normalised(score(evaluate_policy(torch.full((MDP["n"], A), 0.25))))) < 1e-9


def test_mixture_dataset_and_terminal_flags():
    b = behaviour_policies()
    s, a, r, s2, d = make_dataset([b["random"], b["expert"]], 2_000, seed=3)
    assert len(s) == 2_000
    assert torch.equal(d, MDP["terminal"][s2])
    assert torch.equal(r != 0, d)                               # only goal / lava transitions carry reward


def test_seed_batched_networks_are_independent():
    torch.manual_seed(0)
    net = agents.bmlp(3, 2, 4, (16,))
    x = torch.randn(3, 5, 2, requires_grad=True)
    y = net(x)
    y[1].sum().backward()
    for p in net.parameters():
        assert p.grad[0].abs().sum() == 0 and p.grad[2].abs().sum() == 0 and p.grad[1].abs().sum() > 0


def test_bcq_threshold_restricts_actions():
    torch.manual_seed(0)
    ag = agents.BCQ(1, 2, A, threshold=1.0)
    x = torch.randn(1, 8, 2)
    p = ag.g(x).softmax(-1)
    assert torch.equal(ag.policy(x), p.argmax(-1))              # threshold 1: only the behaviour mode is allowed


def test_iql_expectile_half_is_sarsa_like_mean():
    """With tau = 0.5 the expectile loss is plain regression, so V converges to the mean of Q over data actions."""
    torch.manual_seed(0)
    u = torch.randn(10_000)
    for tau, expect in [(0.5, u.mean()), (0.9, None)]:
        v = torch.zeros((), requires_grad=True)
        opt = torch.optim.Adam([v], 0.05)
        for _ in range(2000):
            d = u - v
            loss = (torch.abs(tau - (d < 0).float()) * d ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        if expect is not None:
            assert abs(v.item() - expect.item()) < 0.02
        else:
            assert v.item() > u.mean().item() + 0.5             # an upper expectile sits well above the mean


def test_bc_learns_expert_and_exact_eval_runs():
    b = behaviour_policies()
    data = [make_dataset([b["expert, no noise"]], 3_000, seed=s) for s in range(2)]
    r = fit("BC", data, steps=1_500, n_evals=1)
    assert min(e["score"] for e in r["final"]) > 90
    ev = exact_eval(agents.DQN(2, 2, A), 2, "cpu")
    assert "bias" in ev[0] and len(ev) == 2
