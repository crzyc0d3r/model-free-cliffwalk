# model-free-cliffwalk

A compact, CPU-only lab for **model-free reinforcement learning**: learning value
functions and policies purely from interaction, without access to the
environment's transition probabilities.

Dynamic programming methods (value/policy iteration) need the full MDP model.
This repo drops that assumption and implements the two families that replace it:

- **Monte Carlo (MC)** methods, which wait for an episode to finish and update
  toward the actual return — unbiased targets, high variance.
- **Temporal-difference (TD)** methods, which bootstrap from the current value
  estimate after every step — biased targets, low variance, online updates.

Two experiments make the trade-offs concrete:

1. **Prediction** — MC vs TD(0) estimating state values of the fixed random
   policy on the classic 5-state random walk, with RMS-error learning curves.
2. **Control** — first-visit MC control, SARSA (on-policy TD), and Q-learning
   (off-policy TD) on the 4x12 Cliff Walking gridworld. Q-learning learns the
   optimal cliff-hugging path; SARSA learns the safer path and collects more
   reward *during* training because exploration keeps pushing Q-learning off
   the cliff. This is the standard illustration of on-policy vs off-policy
   learning and of maximization effects in TD control.

The environments are implemented inline (no gym dependency) so everything runs
in seconds on any machine.

## Code map

| File | Responsibility |
|------|----------------|
| `gridworld.py` | Inline environments: `RandomWalk` (prediction) and `CliffWalk` (control), plus ASCII policy rendering |
| `prediction.py` | Every-visit constant-alpha MC prediction, TD(0) prediction, RMS-error utilities |
| `control.py` | First-visit MC control, SARSA, Q-learning, epsilon-greedy policy, curve smoothing |
| `main.py` | Runs both experiments, prints learned policies, saves the two PNG plots |
| `requirements.txt` | numpy + matplotlib |

## Architecture

```mermaid
flowchart LR
    subgraph Environments
        RW[RandomWalk]
        CW[CliffWalk]
    end
    subgraph Prediction
        MCP[MC prediction]
        TD0[TD0 prediction]
    end
    subgraph Control
        MCC[MC control]
        SAR[SARSA]
        QL[Q-learning]
    end
    RW --> MCP --> CMP1[RMS error curves]
    RW --> TD0 --> CMP1
    CW --> MCC --> CMP2[Return curves + greedy policies]
    CW --> SAR --> CMP2
    CW --> QL --> CMP2
    CMP1 --> MAIN[main.py plots]
    CMP2 --> MAIN
```

## Run it

```bash
pip install -r requirements.txt
python main.py
```

Console output shows final RMS errors, the two learned greedy policies as
ASCII grids, and mean online returns. Plots are written to
`prediction_mc_vs_td.png` and `control_cliffwalk.png`.

Individual pieces also run standalone:

```bash
python prediction.py   # just the MC vs TD(0) comparison
```

## What to look for

- TD(0) usually reaches a lower RMS error faster than MC at the same step
  size — the bias-variance trade-off in action.
- SARSA's greedy policy detours away from the cliff; Q-learning's runs right
  along it. Compare the ASCII grids.
- Q-learning's *online* return is worse than SARSA's despite learning the
  optimal policy: off-policy learning optimizes the greedy target while the
  behaviour policy still explores.

## Further reading

- Sutton & Barto, *Reinforcement Learning: An Introduction* (chapters 5-6),
  the source of both classic experiments: <http://incompleteideas.net/book/the-book.html>
