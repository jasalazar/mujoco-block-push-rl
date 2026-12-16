from pathlib import Path
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
from push_env import PushEnv

HERE = Path(__file__).parent
MAX_STEPS = 250
N_EPISODES = 50
SEEDS = [0, 1, 2]
SETUPS = ["fixed", "random"]
TEST_FRICTIONS = [0.05, 0.1, 0.2, 0.5, 1.2, 2.0]

def success_rate(model, stats, friction):
    env = gym.wrappers.TimeLimit(
        PushEnv(friction_range=(friction, friction)), max_episode_steps=MAX_STEPS
    )
    successes = 0
    for episode in range(N_EPISODES):
        obs, info = env.reset(seed=1000 + episode)  # same 50 setups for every model
        while True:
            action, _ = model.predict(stats.normalize_obs(obs), deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        successes += info["is_success"]
    return successes / N_EPISODES

header = "friction | " + " | ".join(f"{name:>15}" for name in SETUPS)
print(f"{header = }")
print("-" * len(header))

def load(name, seed):
    model = PPO.load(HERE / f"ppo_friction_{name}_seed{seed}_norm")
    stats = VecNormalize.load(HERE / f"ppo_friction_{name}_seed{seed}_norm_stats.pkl",\
                            DummyVecEnv([lambda: PushEnv()]))
    stats.training = False  # use the saved scaling as it is; don't keep updating it
    return model, stats

models = {(name, seed): load(name, seed) for name in SETUPS for seed in SEEDS}

for friction in TEST_FRICTIONS:
    cells = []
    for name in SETUPS:
        rates = [success_rate(*models[(name, seed)], friction) for seed in SEEDS]
        per_seed = " ".join(f"{rate:.0%}" for rate in rates)
        cells.append(f"{per_seed:>15}")
    print(f"{friction:>8} | " + " | ".join(cells))
