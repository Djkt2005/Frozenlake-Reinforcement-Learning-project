# FrozenLake Q-Learning (Beginner Friendly)

Train and evaluate a simple tabular Q-Learning agent on the classic OpenAI Gym `FrozenLake-v1` environment. Works for both slippery and deterministic variants.

## Quickstart

```bash
pip install -r requirements.txt

# Train (quick run)
python train.py --episodes 2000 --alpha 0.1 --gamma 0.99 --epsilon 1.0 --epsilon-decay 0.995 --is_slippery

# Evaluate a saved table
python eval.py --load-path models/q_table.npy --episodes 20 --is_slippery
```

Files output during training:
- `models/q_table.npy` — saved Q-table.
- `plots/reward_curve.png` — reward & moving-average curve.

Example training log (snippet):
```
Training on FrozenLake-v1 (is_slippery=True)
Episode     1/2000 | avg reward: 0.000 | success rate: 0.000 | epsilon: 0.995
Episode   200/2000 | avg reward: 0.030 | success rate: 0.050 | epsilon: 0.368
Episode   400/2000 | avg reward: 0.120 | success rate: 0.220 | epsilon: 0.136
Saved Q-table to models/q_table.npy
Saved reward plot to plots/reward_curve.png
Final success rate (last 200 episodes): 0.320
```

## Scripts
- `train.py` — trains a Q-learning agent. Key args: `--env FrozenLake-v1`, `--is_slippery`, `--episodes`, `--max-steps`, `--alpha`, `--gamma`, `--epsilon`, `--epsilon-decay`, `--seed`, `--save-path`, `--log-interval`.
- `eval.py` — loads a Q-table and runs greedy evaluation. Optional: `--record-video path` to save episodes, `--render-policy` to print the greedy policy grid.
- `plots.py` — plots episode rewards and moving averages.
- `policy_visualizer.py` — prints the greedy policy as arrows and top Q-values.
- `model_utils.py` — save/load helpers for Q-tables.
- `tests/test_q_learning.py` — basic pytest checks.

## Q-Learning refresher
- **Q-table** stores action values `Q[s, a]` for each state-action pair.
- **Epsilon-greedy**: with probability `epsilon`, pick a random action to explore; otherwise choose `argmax_a Q[s,a]`.
- **Update rule**: `Q[s,a] += alpha * (reward + gamma * max(Q[s', :]) - Q[s,a])`.
    - `alpha` (learning rate): how strongly to update with new info.
    - `gamma` (discount): weight for future rewards.
    - `epsilon` and `epsilon-decay`: control exploration -> exploitation over time.

Tips: Increase `--episodes` (e.g., 5000+) for better policies, especially when `--is_slippery` is on. Deterministic (`--is_slippery` off) trains faster.

## Testing

```bash
pytest
```

## Optional bonus
- `eval.py --record-video videos` saves short MP4s (if the Gym wrapper is available).
- `eval.py --render-policy` prints the greedy policy grid and top Q-values per state.

