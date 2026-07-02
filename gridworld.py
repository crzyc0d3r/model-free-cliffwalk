"""Inline environments for model-free RL experiments.

Two tiny, dependency-free environments:

* ``RandomWalk`` -- the classic 5-state chain used to compare Monte Carlo
  and TD(0) *prediction* (no actions, fixed random behaviour).
* ``CliffWalk`` -- the 4x12 gridworld used to compare SARSA and Q-learning
  *control*. Stepping into the cliff costs -100 and teleports the agent
  back to the start; every other step costs -1.
"""

from __future__ import annotations

import random


class RandomWalk:
    """States 0..6 where 0 and 6 are terminal. Start in the middle (3).

    Reward is +1 for reaching the right terminal state, 0 otherwise.
    True values of the non-terminal states are 1/6 .. 5/6.
    """

    N_STATES = 7  # including both terminals
    START = 3
    TRUE_VALUES = [i / 6.0 for i in range(7)]  # V(0)=0 .. V(6)=1

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)
        self.state = self.START

    def reset(self) -> int:
        self.state = self.START
        return self.state

    def step(self) -> tuple[int, float, bool]:
        """Move left or right with equal probability."""
        self.state += self.rng.choice((-1, 1))
        done = self.state in (0, self.N_STATES - 1)
        reward = 1.0 if self.state == self.N_STATES - 1 else 0.0
        return self.state, reward, done


# Actions for CliffWalk
UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
ACTIONS = (UP, RIGHT, DOWN, LEFT)
ACTION_NAMES = {UP: "^", RIGHT: ">", DOWN: "v", LEFT: "<"}


class CliffWalk:
    """The 4x12 cliff-walking gridworld.

    Layout (row 3 is the bottom row)::

        . . . . . . . . . . . .
        . . . . . . . . . . . .
        . . . . . . . . . . . .
        S C C C C C C C C C C G

    ``S`` start, ``G`` goal, ``C`` cliff. Falling off the cliff gives -100
    and resets the agent to the start; every other transition gives -1.
    """

    ROWS = 4
    COLS = 12

    def __init__(self) -> None:
        self.start = (self.ROWS - 1, 0)
        self.goal = (self.ROWS - 1, self.COLS - 1)
        self.cliff = {(self.ROWS - 1, c) for c in range(1, self.COLS - 1)}
        self.pos = self.start

    @property
    def n_states(self) -> int:
        return self.ROWS * self.COLS

    @property
    def n_actions(self) -> int:
        return len(ACTIONS)

    def state_id(self, pos: tuple[int, int]) -> int:
        return pos[0] * self.COLS + pos[1]

    def reset(self) -> int:
        self.pos = self.start
        return self.state_id(self.pos)

    def step(self, action: int) -> tuple[int, float, bool]:
        row, col = self.pos
        if action == UP:
            row -= 1
        elif action == DOWN:
            row += 1
        elif action == LEFT:
            col -= 1
        elif action == RIGHT:
            col += 1
        row = min(max(row, 0), self.ROWS - 1)
        col = min(max(col, 0), self.COLS - 1)
        self.pos = (row, col)

        if self.pos in self.cliff:
            self.pos = self.start
            return self.state_id(self.pos), -100.0, False
        if self.pos == self.goal:
            return self.state_id(self.pos), -1.0, True
        return self.state_id(self.pos), -1.0, False

    def render_policy(self, q) -> str:
        """Return an ASCII rendering of the greedy policy under ``q``."""
        lines = []
        for r in range(self.ROWS):
            cells = []
            for c in range(self.COLS):
                pos = (r, c)
                if pos == self.goal:
                    cells.append("G")
                elif pos in self.cliff:
                    cells.append("#")
                else:
                    s = self.state_id(pos)
                    best = max(ACTIONS, key=lambda a: q[s][a])
                    cells.append(ACTION_NAMES[best])
            lines.append(" ".join(cells))
        return "\n".join(lines)
