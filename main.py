"""Run the full model-free learning experiment suite.

1. MC vs TD(0) prediction on the 5-state random walk (RMS error curves).
2. MC control vs SARSA vs Q-learning on CliffWalk (online return curves
   plus ASCII renderings of the learned greedy policies).

Outputs:
    prediction_mc_vs_td.png
    control_cliffwalk.png
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from control import mc_control, q_learning, sarsa, smooth
from gridworld import CliffWalk
from prediction import averaged_rms, mc_prediction, td0_prediction

EPISODES_PREDICTION = 100
EPISODES_CONTROL = 500


def run_prediction() -> None:
    print("=" * 60)
    print("Prediction: Monte Carlo vs TD(0) on the random walk")
    print("=" * 60)
    mc = averaged_rms(mc_prediction, EPISODES_PREDICTION)
    td = averaged_rms(td0_prediction, EPISODES_PREDICTION)
    print(f"RMS error after {EPISODES_PREDICTION} episodes (avg of 50 runs)")
    print(f"  Monte Carlo : {mc[-1]:.4f}")
    print(f"  TD(0)       : {td[-1]:.4f}")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(mc, label="Monte Carlo (alpha=0.05)")
    ax.plot(td, label="TD(0) (alpha=0.05)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("RMS error (non-terminal states)")
    ax.set_title("Prediction on the 5-state random walk")
    ax.legend()
    fig.tight_layout()
    fig.savefig("prediction_mc_vs_td.png", dpi=120)
    print("saved prediction_mc_vs_td.png\n")


def run_control() -> None:
    print("=" * 60)
    print("Control: MC vs SARSA vs Q-learning on CliffWalk")
    print("=" * 60)
    q_mc, ret_mc = mc_control(episodes=EPISODES_CONTROL, seed=1)
    q_sarsa, ret_sarsa = sarsa(episodes=EPISODES_CONTROL, seed=1)
    q_ql, ret_ql = q_learning(episodes=EPISODES_CONTROL, seed=1)

    env = CliffWalk()
    print("\nGreedy policy learned by SARSA (safe path):")
    print(env.render_policy(q_sarsa))
    print("\nGreedy policy learned by Q-learning (optimal cliff-hugging path):")
    print(env.render_policy(q_ql))

    last = 50
    print(f"\nMean online return over the last {last} episodes:")
    print(f"  MC control : {sum(ret_mc[-last:]) / last:8.1f}")
    print(f"  SARSA      : {sum(ret_sarsa[-last:]) / last:8.1f}")
    print(f"  Q-learning : {sum(ret_ql[-last:]) / last:8.1f}")
    print(
        "\nQ-learning finds the shorter path but earns less during training:"
        "\nepsilon-greedy exploration keeps stepping it off the cliff."
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(smooth(ret_mc), label="MC control")
    ax.plot(smooth(ret_sarsa), label="SARSA")
    ax.plot(smooth(ret_ql), label="Q-learning")
    ax.set_ylim(-200, 0)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Return per episode (smoothed)")
    ax.set_title("Online performance on CliffWalk (epsilon = 0.1)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("control_cliffwalk.png", dpi=120)
    print("saved control_cliffwalk.png")


if __name__ == "__main__":
    run_prediction()
    run_control()
