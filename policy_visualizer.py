"""Utility to print a human-readable policy grid and Q-table heatmap-ish text."""

from __future__ import annotations

from typing import Iterable, List

import numpy as np

try:
    import gymnasium as gym  # type: ignore
except ImportError:
    import gym  # type: ignore


ACTION_SYMBOLS = {0: "←", 1: "↓", 2: "→", 3: "↑"}


def _get_grid_shape(env) -> tuple[int, int]:
    if hasattr(env, "nrow") and hasattr(env, "ncol"):
        return int(env.nrow), int(env.ncol)
    size = int(np.sqrt(env.observation_space.n))
    return size, size


def _reshape_policy(policy: Iterable[int], shape: tuple[int, int]) -> List[List[int]]:
    policy = list(policy)
    nrow, ncol = shape
    return [policy[i * ncol : (i + 1) * ncol] for i in range(nrow)]


def print_policy(q_table: np.ndarray, env_id: str, is_slippery: bool) -> None:
    """Print greedy policy as arrows and show top Q-values per state."""
    env = gym.make(env_id, is_slippery=is_slippery)
    nrow, ncol = _get_grid_shape(env)
    greedy_actions = np.argmax(q_table, axis=1)
    grid = _reshape_policy(greedy_actions, (nrow, ncol))

    print("Policy grid (state index : best action):")
    for r, row in enumerate(grid):
        row_str = " | ".join(
            f"{r*ncol + c:2d}:{ACTION_SYMBOLS.get(act, '?')}" for c, act in enumerate(row)
        )
        print(row_str)

    print("\nTop Q-values per state (state: max_q):")
    for state, values in enumerate(q_table):
        print(f"{state:2d}: {np.max(values):.3f} ({ACTION_SYMBOLS[int(np.argmax(values))]})")

