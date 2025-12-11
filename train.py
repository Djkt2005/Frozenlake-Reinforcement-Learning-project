"""Train a tabular Q-Learning agent on FrozenLake."""

from __future__ import annotations

import argparse
import os
import random
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

try:
    import gymnasium as gym  # type: ignore
except ImportError:
    import gym  # type: ignore

from model_utils import save_q_table
from plots import plot_rewards


ACTION_MEANINGS = {0: "←", 1: "↓", 2: "→", 3: "↑"}


@dataclass
class TrainingConfig:
    env_id: str = "FrozenLake-v1"
    is_slippery: bool = False
    episodes: int = 2000
    max_steps: int = 100
    alpha: float = 0.1
    gamma: float = 0.99
    epsilon: float = 1.0
    epsilon_decay: float = 0.995
    min_epsilon: float = 0.01
    seed: int = 1
    save_path: str = "models/q_table.npy"
    log_interval: int = 200


def set_global_seeds(seed: int) -> None:
    """Set seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)


def create_env(env_id: str, is_slippery: bool, seed: int):
    """Create the FrozenLake environment with the requested slipperiness."""
    env = gym.make(env_id, is_slippery=is_slippery)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    return env


def epsilon_greedy_action(
    q_table: np.ndarray, state: int, epsilon: float, rng: np.random.Generator
) -> int:
    """Choose a random action with prob epsilon, else the greedy best action."""
    if rng.random() < epsilon:
        return rng.integers(0, q_table.shape[1])
    return int(np.argmax(q_table[state]))


def update_q_value(
    q_table: np.ndarray,
    state: int,
    action: int,
    reward: float,
    next_state: int,
    alpha: float,
    gamma: float,
) -> None:
    """Apply the Q-Learning update rule in-place."""
    best_next = np.max(q_table[next_state])
    td_target = reward + gamma * best_next
    td_error = td_target - q_table[state, action]
    q_table[state, action] += alpha * td_error


def run_episode(
    env,
    q_table: np.ndarray,
    max_steps: int,
    epsilon: float,
    alpha: float,
    gamma: float,
    rng: np.random.Generator,
) -> Tuple[float, bool, float]:
    """Run a single training episode and update the Q-table."""
    obs = env.reset()
    state = obs[0] if isinstance(obs, tuple) else obs
    total_reward = 0.0
    for _ in range(max_steps):
        action = epsilon_greedy_action(q_table, state, epsilon, rng)
        step_out = env.step(action)
        if len(step_out) == 5:
            next_state, reward, terminated, truncated, _info = step_out
            done = terminated or truncated
        else:
            next_state, reward, done, _info = step_out
        update_q_value(q_table, state, action, reward, next_state, alpha, gamma)
        state = next_state
        total_reward += reward
        if done:
            break
    success = total_reward > 0
    return total_reward, success, epsilon


def train_agent(config: TrainingConfig):
    """Train the Q-learning agent and return metrics."""
    set_global_seeds(config.seed)
    env = create_env(config.env_id, config.is_slippery, config.seed)
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    q_table = np.zeros((n_states, n_actions))

    rewards: List[float] = []
    successes: List[float] = []
    epsilons: List[float] = []

    rng = np.random.default_rng(config.seed)
    epsilon = config.epsilon

    for episode in range(1, config.episodes + 1):
        episode_reward, success, epsilon = run_episode(
            env,
            q_table,
            config.max_steps,
            epsilon,
            config.alpha,
            config.gamma,
            rng,
        )
        rewards.append(episode_reward)
        successes.append(float(success))
        epsilons.append(epsilon)

        # Decay exploration rate so the agent shifts to exploitation over time.
        epsilon = max(config.min_epsilon, epsilon * config.epsilon_decay)

        if episode % config.log_interval == 0 or episode == 1:
            avg_reward = np.mean(rewards[-config.log_interval:])
            avg_success = np.mean(successes[-config.log_interval:])
            print(
                f"Episode {episode:5d}/{config.episodes} | "
                f"avg reward: {avg_reward:.3f} | "
                f"success rate: {avg_success:.3f} | "
                f"epsilon: {epsilon:.3f}"
            )

    env.close()
    return q_table, rewards, successes, epsilons


def parse_args() -> TrainingConfig:
    parser = argparse.ArgumentParser(description="Train Q-Learning on FrozenLake.")
    parser.add_argument("--env", dest="env_id", default="FrozenLake-v1")
    parser.add_argument("--is_slippery", action="store_true", default=False)
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--epsilon", type=float, default=1.0)
    parser.add_argument("--epsilon-decay", type=float, default=0.995)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--save-path", type=str, default="models/q_table.npy")
    parser.add_argument("--log-interval", type=int, default=200)
    return TrainingConfig(**vars(parser.parse_args()))


def main() -> None:
    config = parse_args()
    print(f"Training on {config.env_id} (is_slippery={config.is_slippery})")
    q_table, rewards, successes, _eps = train_agent(config)
    save_q_table(config.save_path, q_table)
    print(f"Saved Q-table to {config.save_path}")
    plot_path = "plots/reward_curve.png"
    try:
        plot_rewards(rewards, save_path=plot_path, window=50, show=False)
        print(f"Saved reward plot to {plot_path}")
    except Exception as exc:  # pragma: no cover - plotting is optional in tests
        print(f"Plotting failed: {exc}")

    final_success = np.mean(successes[-config.log_interval :]) if successes else 0.0
    print(f"Final success rate (last {config.log_interval} episodes): {final_success:.3f}")


if __name__ == "__main__":
    main()

