# Offline RL lab: learning from a fixed dataset, scored exactly

Offline RL learns a policy from logged data only: no further interaction. The central danger is
**extrapolation error**. A Q-learner trusts its own estimates for actions the dataset never shows, and
because it then maximizes over them, those errors turn into overestimation.

This lab implements five learners from scratch in PyTorch and trains them on fixed datasets from a
stochastic gridworld whose dynamics are known exactly. Two things are therefore computed exactly rather
than estimated by rollouts:
* **every learned policy's value**, by solving V^π = (I − γP_π)⁻¹ r_π;
* **every critic's error**, as Q(s, π(s)) − V^π(s).

![benchmark](docs/benchmark.png)

## The environment

```
. . . . . . . . . . . .
. . . . . . . . . . . .
. . . # # # # # # . . .
. . . . . . . . # . . .
. . . . . . . . # . . .
. . . . . . . . . . . .
. . . . . . . . . . . .
S L L L L L L L L L L G
```

* **Moves:** 4 actions. With probability 0.2 the agent slips to a uniformly random action.
* **Rewards:** the goal gives +1 and lava −1, and both end the episode. γ = 0.95.
* **Starts:** episodes start anywhere in the left column.
* **Optimal policy:** the shortest route hugs the lava, where a slip is fatal. The optimal policy (value
  iteration, J* = 0.3625) keeps its distance.
* **Normalised score:** 100 = optimal, 0 = the uniformly random policy.

## Learners

| learner | idea |
|---|---|
| BC | behaviour cloning: supervised imitation of the dataset's actions |
| DQN | double DQN on the fixed data, with no constraint (the "naive offline" baseline) |
| BCQ (discrete; Fujimoto et al. 2019) | maximise Q only over actions the behaviour model gives ≥ threshold × its top action's probability |
| CQL(H) (Kumar et al. 2020) | add α·(logsumexp_a Q(s,a) − Q(s, a_data)): push down unseen actions, push up seen ones |
| IQL (Kostrikov et al. 2022) | expectile regression of V on Q(s, a_data) (never queries unseen actions), then advantage-weighted BC |

* **Datasets:** 10,000 transitions, drawn from one of these behaviour policies:
  * uniform random (never reaches the goal);
  * risky: hugs the lava, 90% of the time;
  * medium: half expert, half random;
  * expert: ε = 0.1;
  * expert with no noise;
  * a random + expert mixture.
* **Training:** 5 seeds trained in parallel as seed-batched networks, 20,000 gradient steps.

## Results (laptop RTX 4050; `docs/results.json`)

### (a) Exact normalised score (mean of 5 seeds; the data-collecting policy in brackets)

| dataset (behaviour score) | BC | DQN | BCQ | CQL | IQL |
|---|---|---|---|---|---|
| random (0.0) | 28.7 | 38.7 | 37.1 | 42.0 | **42.5** |
| risky (−16.5) | −2.1 | **40.5** | −2.1 | −2.1 | −2.1 |
| medium (37.8) | **100.0** | 88.2 | 99.7 | **100.0** | **100.0** |
| expert (89.7) | **100.0** | 84.9 | **100.0** | **100.0** | **100.0** |
| expert, no noise (100.0) | **100.0** | 35.9 | **100.0** | **100.0** | **100.0** |
| random + expert (44.9) | 99.9 | 84.6 | 96.4 | 99.9 | **100.0** |

### (b) Exact critic error at the start states

The table gives Q(s, π(s)) − V^π(s); positive means overestimation.

| dataset | DQN | BCQ | CQL | IQL |
|---|---|---|---|---|
| random | **+12.0** | +0.36 | +0.85 | −0.06 |
| expert, no noise | **+85.0** | −0.001 | −0.011 | 0.000 |
| medium | +0.09 | +0.007 | +2.65 | −0.20 |

What the numbers show:

* **Extrapolation error is real and measurable.** On the noise-free expert data, every state shows only
  one action. Unconstrained DQN then believes its returns are 85 units higher than they are (the true
  values are at most 1), and its policy scores 36.
  * BC, BCQ, CQL and IQL all score 100 on the same data.
* **Narrow data rewards staying close to it.** Medium, expert and mixed data are solved (≥ 96) by every
  constrained method. BC is already perfect there, because the greedy argmax of a 50%-expert policy is the
  expert.
* **On the risky dataset, staying close to the data is the wrong bias.**
  * The constrained methods all reproduce a greedy version of the lava-hugging route (−2.1).
  * Unconstrained DQN, whose extrapolation is usually a liability, finds a safer route here (40.5).
  * The data covers the states near the lava well enough for DQN's estimates to steer away from it.
  * This is a reminder that "conservative" is a prior, not a guarantee.
* **CQL is conservative in its loss, not in Q(s, π(s)).** Its critic overestimates its own greedy action,
  and more so with stronger penalties: +0.09 at α = 0 up to +7.2 at α = 10, panel (e).
  * The penalty raises Q on dataset actions as well as lowering it on unseen ones.
  * At the tabular optimum, Q(s, a_data) is shifted up by roughly α(1 − softmax probability of a).
  * The CQL paper's lower bound is on the policy's value **in expectation**, for the variant analysed
    there, not a pointwise bound on Q(s, π(s)).
  * The *policy* is still excellent: score 100 for every α ≥ 1.
* **IQL is the only learner that slightly underestimates everywhere:** −0.03 to −0.2. That is what
  expectile regression with τ < 1 on dataset actions should do. As τ → 1 the bias goes to zero
  (−0.40 at τ = 0.5, +0.005 at τ = 0.97). The score stays 100 throughout.

### (d) How much data? (medium dataset)

| transitions | BC | DQN | BCQ | CQL | IQL |
|---|---|---|---|---|---|
| 1,000 | 83.1 | 45.2 | 96.9 | 75.3 | **97.1** |
| 3,000 | 99.3 | 44.3 | 98.4 | 99.8 | **99.9** |
| 10,000 | 100.0 | 88.2 | 99.7 | 100.0 | 100.0 |
| 100,000 | 100.0 | 85.4 | 100.0 | 100.0 | 100.0 |

* BCQ and IQL are the most data-efficient.
* DQN never becomes reliable, even with 100k transitions: its seeds range from 62 to 97.

### (e, f) Knobs (medium dataset)

* **CQL α:** 0 → 88.2 (plain DQN); 0.1 → 99.7; ≥ 1 → 100.
* **BCQ threshold:** 0 and 0.1 → 88 (no constraint); ≥ 0.3 → 100.
* **IQL τ:** 100 for every τ in {0.5, 0.7, 0.9, 0.97}.

## Honest caveats

* A tabular-sized MDP (88 cells) with neural function approximation. Exact evaluation is the point, but
  results on high-dimensional benchmarks (D4RL) can differ.
* Every dataset has 10,000 transitions, so even "expert" data covers most cells. The narrow-coverage regime
  is represented by the noise-free expert and the 1k–3k size points.
* One hyper-parameter setting per method (apart from the knob sweeps), shared across datasets.
* The GPU was shared with other benchmarks during the run, so the logged wall-clock seconds are not
  comparable across methods.

## Run it

```bash
pip install -e ".[dev]"
pytest -q                                    # 9 tests
python -m offrl benchmark                    # main + size + knobs, ~2.3 h on a laptop GPU (5 seeds batched)
python -m offrl benchmark --quick            # smoke test
python -m offrl benchmark --only knobs       # re-run one stage, merged into docs/results.json
```

The tests check:
* the transition matrix is stochastic and terminal states absorb;
* exact policy evaluation matches Monte Carlo;
* value iteration is optimal;
* the normalised-score endpoints;
* mixture datasets and terminal flags;
* seed-batched networks are independent;
* the BCQ threshold restricts actions;
* IQL with τ = 0.5 is a SARSA-like mean;
* BC learns the expert and exact evaluation runs.

## Layout

```
src/offrl/
  mdp.py          gridworld with explicit P and R, exact policy evaluation, value iteration, behaviour policies, data collection
  agents.py       seed-batched BC, DQN, BCQ, CQL, IQL
  train.py        datasets, training loop, exact scoring and exact critic error
  experiments.py  stages: main (6 datasets), size, knobs
  cli.py          `python -m offrl benchmark`, figure
```

## References

* S. Fujimoto, D. Meger, D. Precup (2019), *Off-policy deep RL without exploration* (BCQ); discrete BCQ (Fujimoto et al. 2019b).
* A. Kumar, A. Zhou, G. Tucker, S. Levine (2020), *Conservative Q-learning for offline RL*.
* I. Kostrikov, A. Nair, S. Levine (2022), *Offline RL with implicit Q-learning*.
* S. Levine, A. Kumar, G. Tucker, J. Fu (2020), *Offline RL: tutorial, review, and perspectives on open problems*.

MIT license.
