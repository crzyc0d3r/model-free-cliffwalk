"""Model-free *control*: Monte Carlo control, SARSA, and Q-learning.

All three learn action values Q(s, a) purely from interaction:

* ``mc_control``   -- on-policy first-visit Monte Carlo with an
  epsilon-greedy policy (waits until an episode ends to update).
* ``sarsa``        -- on-policy TD control; the target uses the action
  the agent will actually take next.
* ``q_learning``   -- off-policy TD control; the target uses the greedy
  (max) action regardless of what the agent does next.

On CliffWalk the difference is visible: Q-learning learns the optimal
path hugging the cliff, SARSA learns a safer path further away, and its
*online* return is higher because epsilon-greedy exploration keeps
knocking Q-learning off the edge.
"""

from __future__ import annotations

import random

import numpy as np

from gridworld import ACTIONS, CliffWalk


def epsilon_greedy(q: np.ndarray, state: int, epsilon: float, rng: random.Random) -> int:
    if rng.random() < epsilon:
        return rng.choice(ACTIONS)
    row = q[state]
    best = np.flatnonzero(row == row.max())
    return int(rng.choice(list(best)))


def mc_control(
    episodes: int = 500,
    epsilon: float = 0.1,
    gamma: float = 1.0,
    seed: int = 0,
    max_steps: int = 10_000,
) -> tuple[np.ndarray, list[float]]:
    """On-policy first-visit MC control with epsilon-greedy exploration."""
    env = CliffWalk()
    rng = random.Random(seed)
    q = np.zeros((env.n_states, env.n_actions))
    counts = np.zeros_like(q)
    returns_per_episode: list[float] = []

    for _ in range(episodes):
        state = env.reset()
        episode: list[tuple[int, int, float]] = []
        done = False
        steps = 0
        while not done and steps < max_steps:
            action = epsilon_greedy(q, state, epsilon, rng)
            next_state, reward, done = env.step(action)
            episode.append((state, action, reward))
            state = next_state
            steps += 1

        returns_per_episode.append(sum(r for _, _, r in episode))

        g = 0.0
        visited: set[tuple[int, int]] = set()
        first_visit_index: dict[tuple[int, int], int] = {}
        for t, (s, a, _) in enumerate(episode):
            if (s, a) not in first_visit_index:
                first_visit_index[(s, a)] = t

        for t in range(len(episode) - 1, -1, -1):
            s, a, r = episode[t]
            g = gamma * g + r
            if first_visit_index[(s, a)] == t and (s, a) not in visited:
                visited.add((s, a))
                counts[s, a] += 1
                q[s, a] += (g - q[s, a]) / counts[s, a]
    return q, returns_per_episode


def sarsa(
    episodes: int = 500,
    alpha: float = 0.5,
    epsilon: float = 0.1,
    gamma: float = 1.0,
    seed: int = 0,
) -> tuple[np.ndarray, list[float]]:
    """On-policy TD control."""
    env = CliffWalk()
    rng = random.Random(seed)
    q = np.zeros((env.n_states, env.n_actions))
    returns_per_episode: list[float] = []

    for _ in range(episodes):
        state = env.reset()
        action = epsilon_greedy(q, state, epsilon, rng)
        total = 0.0
        done = False
        while not done:
            next_state, reward, done = env.step(action)
            total += reward
            if done:
                target = reward
            else:
                next_action = epsilon_greedy(q, next_state, epsilon, rng)
                target = reward + gamma * q[next_state, next_action]
            q[state, action] += alpha * (target - q[state, action])
            if not done:
                state, action = next_state, next_action
        returns_per_episode.append(total)
    return q, returns_per_episode


def q_learning(
    episodes: int = 500,
    alpha: float = 0.5,
    epsilon: float = 0.1,
    gamma: float = 1.0,
    seed: int = 0,
) -> tuple[np.ndarray, list[float]]:
    """Off-policy TD control (the max operator makes it off-policy)."""
    env = CliffWalk()
    rng = random.Random(seed)
    q = np.zeros((env.n_states, env.n_actions))
    returns_per_episode: list[float] = []

    for _ in range(episodes):
        state = env.reset()
        total = 0.0
        done = False
        while not done:
            action = epsilon_greedy(q, state, epsilon, rng)
            next_state, reward, done = env.step(action)
            total += reward
            target = reward + (0.0 if done else gamma * q[next_state].max())
            q[state, action] += alpha * (target - q[state, action])
            state = next_state
        returns_per_episode.append(total)
    return q, returns_per_episode


def smooth(values: list[float], window: int = 10) -> np.ndarray:
    """Simple moving average used for plotting noisy return curves."""
    arr = np.asarray(values, dtype=float)
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")
