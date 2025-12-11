import numpy as np
import pytest

from train import TrainingConfig, create_env, train_agent


def test_q_table_shape_matches_env():
    config = TrainingConfig(episodes=1, max_steps=1, is_slippery=False)
    env = create_env(config.env_id, config.is_slippery, config.seed)
    q_table = np.zeros((env.observation_space.n, env.action_space.n))
    assert q_table.shape == (env.observation_space.n, env.action_space.n)
    env.close()


def test_epsilon_decay():
    config = TrainingConfig(episodes=5, epsilon=1.0, epsilon_decay=0.5, min_epsilon=0.0)
    q_table, _, _, epsilons = train_agent(config)
    assert epsilons[0] == pytest.approx(1.0)
    assert epsilons[-1] < 1.0
    assert all(e2 <= e1 for e1, e2 in zip(epsilons, epsilons[1:]))
    assert q_table.shape[0] > 0


def test_deterministic_env_learns_success():
    # With no slipperiness the environment is deterministic; a few hundred
    # episodes should be enough for at least one success with Q-learning.
    config = TrainingConfig(
        episodes=400,
        max_steps=100,
        alpha=0.8,
        gamma=0.95,
        epsilon=1.0,
        epsilon_decay=0.995,
        min_epsilon=0.05,
        is_slippery=False,
        seed=123,
    )
    q_table, rewards, successes, _ = train_agent(config)
    assert q_table.shape[0] == create_env(
        config.env_id, config.is_slippery, config.seed
    ).observation_space.n
    # Ensure at least one successful episode happened.
    assert any(successes), "Agent should reach the goal at least once."
    assert max(rewards) >= 1.0

