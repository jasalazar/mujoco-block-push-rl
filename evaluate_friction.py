from pathlib import Path
from stable_baselines3 import PPO
from push_env import make_env

HERE = Path(__file__).parent
N_EPISODES = 50
SEEDS = [0, 1, 2]
SETUPS = ["fixed", "random"]
TEST_FRICTIONS = [0.05, 0.1, 0.2, 0.5, 1.2, 2.0]
MEMORY_FRAMES = 4  # must match training
SUFFIX = "_mem"     # which set of models to check


def success_rate(model, friction):
    env = make_env((friction, friction), MEMORY_FRAMES)
    successes = 0
    for episode in range(N_EPISODES):
        obs, info = env.reset(seed=1000 + episode)  # Same 50 setups for every model
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        successes += info["is_success"]
    return successes / N_EPISODES


header = "friction | " + " | ".join(f"{name:>15}" for name in SETUPS)
print(f"{header = }")
print("-" * len(header))

models = {(name, seed): PPO.load(HERE / f"ppo_friction_{name}_seed{seed}{SUFFIX}") for name in SETUPS for seed in SEEDS}

for friction in TEST_FRICTIONS:
    cells = []
    for name in SETUPS:
        rates = [success_rate(models[(name, seed)], friction) for seed in SEEDS]
        per_seed = " ".join(f"{rate:.0%}" for rate in rates)
        cells.append(f"{per_seed:>15}")
    print(f"{friction:>8} | " + " | ".join(cells))
