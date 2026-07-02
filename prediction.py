"""Model-free *prediction*: Monte Carlo vs TD(0) on the random walk.

Both methods estimate the state-value function of the fixed random policy
without knowing the transition probabilities. The experiment reproduces
the classic bias-variance picture:

* MC targets (full returns) are unbiased but high variance.
* TD(0) targets (one-step bootstrap) are biased but low variance and
  usually converge faster on this task.
"""

from __future__ import annotations

import random

import numpy as np

from gridworld import RandomWalk


def mc_prediction(
    episodes: int, alpha: float = 0.05, seed: int = 0
) -> np.ndarray:
    """Every-visit constant-alpha Monte Carlo prediction.

    Returns an array of shape (episodes, 7): the value estimates after
    each episode.
    """
    env = RandomWalk(seed=seed)
    v = np.full(RandomWalk.N_STATES, 0.5)
    v[0] = 0.0
    v[-1] = 0.0  # terminal values are irrelevant; keep at 0
    history = np.zeros((episodes, RandomWalk.N_STATES))

    for ep in range(episodes):
        state = env.reset()
        trajectory: list[int] = [state]
        rewards: list[float] = []
        done = False
        while not done:
            state, reward, done = env.step()
            trajectory.append(state)
            rewards.append(reward)

        # Undiscounted return: G_t is just the sum of remaining rewards.
        g = 0.0
        for t in range(len(rewards) - 1, -1, -1):
            g += rewards[t]
            s = trajectory[t]
            v[s] += alpha * (g - v[s])
        history[ep] = v
    return history


def td0_prediction(
    episodes: int, alpha: float = 0.05, seed: int = 0
) -> np.ndarray:
    """TD(0) prediction with constant step size."""
    env = RandomWalk(seed=seed)
    v = np.full(RandomWalk.N_STATES, 0.5)
    v[0] = 0.0
    v[-1] = 0.0
    history = np.zeros((episodes, RandomWalk.N_STATES))

    for ep in range(episodes):
        state = env.reset()
        done = False
        while not done:
            next_state, reward, done = env.step()
            target = reward + (0.0 if done else v[next_state])
            v[state] += alpha * (target - v[state])
            state = next_state
        history[ep] = v
    return history


def rms_error(history: np.ndarray) -> np.ndarray:
    """RMS error over the five non-terminal states, per episode."""
    true = np.array(RandomWalk.TRUE_VALUES)
    diffs = history[:, 1:-1] - true[1:-1]
    return np.sqrt((diffs**2).mean(axis=1))


def averaged_rms(method, episodes: int, runs: int = 50) -> np.ndarray:
    """Average RMS learning curves over several independent runs."""
    curves = np.zeros((runs, episodes))
    for r in range(runs):
        curves[r] = rms_error(method(episodes, seed=r))
    return curves.mean(axis=0)


if __name__ == "__main__":
    random.seed(0)
    episodes = 100
    mc = averaged_rms(mc_prediction, episodes)
    td = averaged_rms(td0_prediction, episodes)
    print(f"final RMS error after {episodes} episodes (50 runs):")
    print(f"  Monte Carlo: {mc[-1]:.4f}")
    print(f"  TD(0):       {td[-1]:.4f}")
