"""Plotting helpers for training rewards."""

from __future__ import annotations

import os
from typing import Iterable, List

import matplotlib.pyplot as plt
import numpy as np


def moving_average(data: Iterable[float], window: int = 50) -> List[float]:
    """Compute a simple moving average over a 1D iterable."""
    data = list(data)
    if not data:
        return []
    window = max(1, window)
    cumsum = np.cumsum(np.insert(data, 0, 0))
    ma = (cumsum[window:] - cumsum[:-window]) / float(window)
    # Pad the front so the output length matches input length.
    pad = [ma[0]] * (window - 1)
    return pad + ma.tolist()


def plot_rewards(
    rewards: Iterable[float],
    save_path: str = "plots/reward_curve.png",
    window: int = 50,
    show: bool = False,
) -> None:
    """
    Plot episode rewards and their moving average.

    Args:
        rewards: Sequence of per-episode rewards.
        save_path: Where to save the PNG plot.
        window: Window size for moving average smoothing.
        show: Whether to display the plot interactively.
    """
    rewards = list(rewards)
    if not rewards:
        raise ValueError("No rewards to plot.")

    ma = moving_average(rewards, window=window)

    plt.figure(figsize=(10, 5))
    plt.plot(rewards, label="Episode reward", alpha=0.7)
    plt.plot(ma, label=f"Moving average (window={window})", linewidth=2)
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("FrozenLake Q-Learning")
    plt.legend()
    plt.grid(True, alpha=0.3)

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close()

