# Block pushing with reinforcement learning in MuJoCo

A pusher learns to push a block onto a randomly placed target, trained with PPO in a MuJoCo simulation. The project then tests whether **friction randomization** makes the policy robust to tables it has never seen, and how **reward design** changes what the robot learns.

Built from scratch as a first step toward sim-to-real robot learning.

## Results

Success rate at each test friction, 50 identical setups per cell, 1 million training steps per policy, 3 seeds per setup (shown in brackets). Friction 0.05 and 2.0 were never seen in training by either setup.

| Test friction | Fixed friction (trained on 0.5) | Random friction (trained on 0.1–1.0) |
| --- | --- | --- |
| 0.05 | 29% (40, 26, 22) | 34% (30, 36, 36) |
| 0.1 | 29% (38, 26, 24) | 37% (28, 50, 34) |
| 0.2 | 27% (34, 26, 22) | 88% (86, 84, 94) |
| 0.5 | 27% (36, 28, 18) | 97% (92, 100, 100) |
| 1.2 | 27% (34, 28, 20) | 99% (100, 100, 98) |
| 2.0 | 25% (36, 22, 18) | 93% (98, 94, 88) |

**Findings**

- Random-friction training reached 88–99% from friction 0.2 upward, including friction 2.0, which it never trained on.
- The fixed-friction policies failed even on their own training friction. Diagnosis showed they had learned a reward shortcut: pushing the block off the table to end the episode early, because every step costs a little reward.
- Neither setup handles very slippery tables (0.05–0.1). The policy sees only a snapshot of the current moment, so it cannot tell a slippery table from a grippy one.

## Reward experiments

Three attempts to remove the off-table shortcut by changing the reward. None beat the original.

| Reward design | Runs ≥ 90% at friction 0.5 (of 6) | Main failure (600 episodes) |
| --- | --- | --- |
| Distance, off-table penalty −10 (original) | 3 | Block pushed off the table |
| Distance, penalty −500 | 1 | Timid robot: 411 timeouts |
| Distance, penalty −150 | 2 | Timid robot: 360 timeouts |
| Progress reward (closer than last step), penalty −10 | 0 | Robot stands still: 556 timeouts |

**Lessons**

- A penalty large enough to stop the shortcut also made the robot afraid to push.
- A progress reward makes standing still worth exactly 0, while early random pushes are slightly negative on average, so the robot learned to stay put.
- Runs are all-or-nothing: almost every run ends ≥ 90% or ≤ 20%. Whether a run discovers the skill matters more than the reward details, so results always need several seeds.

## The environment

- **Observation (10 numbers):** pusher x, y · block x, y · target x, y · pusher velocity x, y · block velocity x, y
- **Action (2 numbers):** motor commands for x and y, each −1 to 1 (up to 10 N)
- **Episode:** up to 250 steps (5 s), 50 decisions per second
- **Success:** block within 5 cm of the target
- **Randomized each episode:** block position, target position (at least 15 cm apart), and optionally friction

> Note: `push_env.py` currently contains the progress-reward version (the last experiment).

## Files

| File | Purpose |
| --- | --- |
| `scene.xml` | MuJoCo world: table, pusher, 200 g block, target marker, two motors |
| `push_env.py` | Gymnasium environment: observations, actions, reward, end conditions, randomization |
| `check_scene.py` | Physics sanity check |
| `test_env.py` | Runs `check_env` and one random episode |
| `train.py` / `evaluate.py` / `watch.py` | Train, evaluate and watch a single policy |
| `train_friction.py` | Trains fixed- and random-friction policies, 3 seeds each |
| `evaluate_friction.py` | Success rate of every policy at 6 friction values |
| `diagnose.py` | Counts how episodes end: success, off-table or timeout |

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python test_env.py
python train_friction.py       # 6 policies, about 2–3 min each on an Apple Silicon Mac
python evaluate_friction.py
python diagnose.py
mjpython watch.py              # on macOS, the viewer needs mjpython
```

Trained models (`*.zip`) are not stored in the repository; the training scripts recreate them.

## Next steps

- Make learning more reliable with the original reward (longer training, observation normalization)
- Give the policy memory of recent snapshots, to test whether slippery tables improve

## Built with

[MuJoCo](https://mujoco.org) · [Gymnasium](https://gymnasium.farama.org) · [Stable-Baselines3](https://stable-baselines3.readthedocs.io)
