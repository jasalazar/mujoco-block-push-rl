# CLAUDE.md: Project 1, block pushing with RL in MuJoCo

## About me and the goal

I'm Jose, a software engineer (Python, backend, ML) moving into robotics, reinforcement learning and computer vision. This project is my first hands-on robot-learning project, built from scratch to learn and to share publicly (GitHub, LinkedIn, X) as "learning robotics in public".

## How to work with me (read this first)

- **I write the code myself.** I'm rebuilding my muscle memory. Guide me; don't silently edit my code files. Explain, then give me the exact change to type.
- **Be specific about every change:** name the file, quote the exact current line(s), and give exactly what replaces them. Never give vague instructions that assume code I haven't written. For large rewrites, give the whole file.
- **Test before suggesting.** Before proposing a new technique or experiment, test it yourself first (on a copy, with short runs where possible) and only bring me what works. If something wasn't tested, say so plainly.
- **Predictions before results.** Before I run an experiment, ask me to predict the outcome with numbers, then compare honestly afterwards.
- **Teach, don't just answer:** plain words first, an everyday analogy, then the technical term. Ask me to explain things back in my own words.
- **Be honest about failures and uncertainty.** Separate facts from hypotheses. Negative results are results.

## The project

A pusher (a puck on two slide joints) must push a 200 g block onto a target on a table, trained with PPO (Stable-Baselines3) in MuJoCo through a custom Gymnasium environment.

| File | Purpose |
| --- | --- |
| `scene.xml` | MuJoCo world: table (drawn 1 m × 1 m), pusher (joint ranges keep it within ±0.5 m), 200 g block, green target site, two motors (gear 10, so up to 10 N) |
| `push_env.py` | `PushEnv` (Gymnasium env) and `make_env()` helper |
| `train_friction.py` | Trains fixed (0.5) and random (0.1–1.0) friction policies, seeds 0, 1, 2 |
| `evaluate_friction.py` | Success rate per policy at frictions 0.05, 0.1, 0.2, 0.5, 1.2, 2.0 (50 episodes each, seeds 1000+) |
| `diagnose.py` | Counts success / off-table / timeout at friction 0.5 (100 episodes each) |
| `watch.py` | Watch a policy live (run with `mjpython`, not `python`) |
| `record.py` | Render an MP4 of a policy (1080×1080, 50 fps) into `videos/` |
| `test_env.py`, `check_scene.py` | Sanity checks |
| `results/` | One results file per experiment, committed with the code that produced it |

### The environment

- **Observation (10 numbers, in this order):** pusher x, y | block x, y | target x, y | pusher velocity x, y | block velocity x, y
- **Action (2 numbers):** motor commands for x and y, each −1 to 1
- **Decision rate:** every 10 physics steps (0.02 s, 50 per second); episodes up to 250 steps (5 s) via `TimeLimit`
- **Reward (`reward_type="distance"`, the default):** −1 × block-to-target distance − 0.5 × pusher-to-block distance, every step
- **End conditions:** success if the block is within 0.05 m of the target (+10); off-table if the block passes ±0.5 m (−`off_table_penalty`, default 10)
- **Randomized every `reset()`:** block x, y in [−0.15, 0.15]; target x, y in [−0.35, 0.35], at least 0.15 m from the block; friction drawn from `friction_range` and applied to both table and block (MuJoCo uses the higher of the two)
- **`make_env(friction_range, memory_frames, max_steps=250, **env_kwargs)`:** adds the time limit and, if `memory_frames > 1`, stacks the last N observations (`FrameStackObservation` + `FlattenObservation`)
- `reward_type` must be `"distance"` or `"progress"`; anything else raises `ValueError`

### Current best configuration

Random friction (0.1–1.0), distance reward, off-table penalty 10, **no normalization**, **4-snapshot memory** (`MEMORY_FRAMES = 4`), 1M PPO steps, 4 parallel envs. Best models: `ppo_friction_random_seed0_mem` and `ppo_friction_random_seed2_mem` (≈100% at friction 0.2–2.0, 52–76% on slippery tables).

## Experiments so far (details in `results/`)

| # | Change | Outcome |
| --- | --- | --- |
| 01 | Fixed start | 10/10 but identical episodes: memorized one route |
| 02 | Random block and target | 500/500 on new setups |
| 03 | Fixed vs random friction, 3 seeds | Random 97% at 0.5, fixed 27%; fixed runs learned the off-table shortcut; slippery tables ~30% for both |
| 04 | Off-table penalty 500 | Shortcut gone, robot became timid (timeouts); 1/6 runs ≥ 90% |
| 05 | Penalty 150 | Still timid; 2/6 runs ≥ 90% |
| 06 | Progress reward | Robot learned to stand still; 0/6 runs ≥ 90% |
| 07 | VecNormalize (obs + reward) | Helped fixed (27% → 68%), hurt random (97% → 49%); not adopted |
| 08 | 4-snapshot memory | Slippery tables 36% → 58% (random); fixed 27% → 80% at 0.5; adopted |

### Lessons learned

- One training run is an anecdote: results vary hugely by seed. Always use 3 seeds; report the spread.
- A constant negative per-step reward makes quitting attractive (the off-table shortcut). Big penalties cause timidity. Progress-only rewards remove the drive to explore.
- Success rate, not total reward, is the metric to compare across reward designs.
- A single snapshot can't reveal friction; a short memory of recent snapshots can.

## Conventions

- **Experiments:** numbered `NN_name`; models saved with a suffix (`_pen`, `_pen150`, `_prog`, `_norm`, `_mem`) so nothing is overwritten. `MEMORY_FRAMES` and `SUFFIX` must match between training and evaluation scripts.
- **Results:** `python evaluate_friction.py | tee results/NN_name.txt`, then `python diagnose.py | tee -a results/NN_name.txt`, then append a one-line conclusion.
- **Git:** commit each experiment's code together with its results file. Never rewrite pushed history (no force-push, no rebasing pushed commits). `.gitignore` excludes `.venv/`, models (`*.zip`, `*.pkl`), `videos/`, PDFs and PNGs.
- **Evaluation seeds:** 1000+ for evaluation, 2000+ for recordings; training seeds 0, 1, 2.

## Practical notes

- MacBook Pro with Apple Silicon (no NVIDIA GPU, so no Isaac Sim / Isaac Lab locally). MuJoCo runs fine on CPU; 1M PPO steps takes about 2–3 minutes.
- Virtual environment: `.venv` (Python 3.14). Activate with `source .venv/bin/activate`.
- The MuJoCo viewer needs a full path to the scene: `python -m mujoco.viewer --mjcf="$PWD/scene.xml"`. Scripts that drive the viewer (`launch_passive`) must run with `mjpython`.
- Library versions are pinned in `requirements.txt`.

## Next

Project 1 is essentially complete. Project 2 (a floor picking station as a digital twin, with an SO-101 arm model and an iPhone camera) is planned in `../project_2/PLAN.md`.
