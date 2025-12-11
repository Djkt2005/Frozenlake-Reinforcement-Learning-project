"""Evaluate a trained Q-Learning agent on FrozenLake."""

from __future__ import annotations

import argparse
import os
from typing import Tuple

import numpy as np

try:
    import gymnasium as gym  # type: ignore
except ImportError:
    import gym  # type: ignore

from model_utils import load_q_table
from policy_visualizer import print_policy


def create_env(env_id: str, is_slippery: bool, seed: int, record_video: str | None):
    """Create env and optionally wrap it with RecordVideo."""
    env = gym.make(env_id, is_slippery=is_slippery, render_mode="ansi")
    env.reset(seed=seed)
    env.action_space.seed(seed)

    if record_video:
        os.makedirs(record_video, exist_ok=True)
        try:
            env = gym.wrappers.RecordVideo(
                env,
                video_folder=record_video,
                episode_trigger=lambda episode: True,
                name_prefix="evaluation",
            )
        except Exception as exc:  # pragma: no cover - wrapper availability differs
            print(f"Video recording unavailable: {exc}")
    return env


def greedy_action(q_table: np.ndarray, state: int) -> int:
    return int(np.argmax(q_table[state]))


def run_episode(env, q_table: np.ndarray, max_steps: int) -> Tuple[float, bool]:
    """Run one evaluation episode with a greedy policy."""
    obs = env.reset()
    state = obs[0] if isinstance(obs, tuple) else obs
    total_reward = 0.0
    for _ in range(max_steps):
        action = greedy_action(q_table, state)
        step_out = env.step(action)
        if len(step_out) == 5:
            next_state, reward, terminated, truncated, _info = step_out
            done = terminated or truncated
        else:
            next_state, reward, done, _info = step_out
        print(env.render())  # render to terminal
        state = next_state
        total_reward += reward
        if done:
            break
    return total_reward, total_reward > 0


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate FrozenLake Q-table.")
    parser.add_argument("--env", dest="env_id", default="FrozenLake-v1")
    parser.add_argument("--is_slippery", action="store_true", default=False)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--load-path", type=str, default="models/q_table.npy")
    parser.add_argument(
        "--record-video",
        type=str,
        default=None,
        help="Directory to save evaluation videos (optional).",
    )
    parser.add_argument(
        "--render-policy",
        action="store_true",
        help="Also print the greedy policy grid to the terminal.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    q_table = load_q_table(args.load_path)
    env = create_env(args.env_id, args.is_slippery, args.seed, args.record_video)

    rewards = []
    successes = []
    for ep in range(1, args.episodes + 1):
        ep_reward, success = run_episode(env, q_table, args.max_steps)
        rewards.append(ep_reward)
        successes.append(success)
        print(
            f"Episode {ep}/{args.episodes} reward={ep_reward:.2f} success={success}"
        )

    env.close()

    avg_reward = float(np.mean(rewards)) if rewards else 0.0
    success_rate = float(np.mean(successes)) if successes else 0.0
    print(f"\nAverage reward: {avg_reward:.3f}")
    print(f"Success rate: {success_rate:.3f}")

    if args.render_policy:
        print("\nGreedy policy (arrows) and Q-values:")
        print_policy(q_table, args.env_id, args.is_slippery)


if __name__ == "__main__":
    main()

