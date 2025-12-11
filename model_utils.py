"""Utility helpers for saving and loading Q-tables."""

from __future__ import annotations

import os
from typing import Any

import numpy as np


def save_q_table(path: str, q_table: np.ndarray) -> None:
    """
    Save a Q-table to disk using numpy's binary format.

    Args:
        path: Destination filepath (e.g., "models/q_table.npy").
        q_table: 2D numpy array of shape (n_states, n_actions).
    """
    if q_table.ndim != 2:
        raise ValueError("Q-table must be 2D (states x actions).")

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.save(path, q_table)


def load_q_table(path: str) -> np.ndarray:
    """
    Load a Q-table from disk with basic validation.

    Args:
        path: Path to the saved Q-table (.npy file).

    Returns:
        Loaded Q-table as a numpy array.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Q-table not found at {path}")

    q_table = np.load(path)
    if q_table.ndim != 2:
        raise ValueError("Loaded Q-table must be 2D (states x actions).")
    return q_table

