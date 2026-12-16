from pathlib import Path
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
from push_env import PushEnv

HERE = Path(__file__).parent
MAX_STEPS = 250
N_EPISODES = 100
FRICTION = 0.5
SEEDS = [0, 1, 2]
SETUPS = ["fixed", "random"]
SUFFIX = "_norm"   # which set of models to check

print(f"friction {FRICTION}, {N_EPISODES} episodes per model")
print(f"{'model':<32} {'success':>8} {'off-table':>10} {'timeout':>8}")

for name in SETUPS:
    for seed in SEEDS:
        model_name = f"ppo_friction_{name}_seed{seed}{SUFFIX}"
        model = PPO.load(HERE / model_name)
        stats = VecNormalize.load(HERE / f"{model_name}_stats.pkl", DummyVecEnv([lambda: PushEnv()]))
        stats.training = False  # use the saved scaling as it is; don't keep updating it
        env = gym.wrappers.TimeLimit(
            PushEnv(friction_range=(FRICTION, FRICTION)), max_episode_steps=MAX_STEPS
        )
        success = off_table = timeout = 0
        for episode in range(N_EPISODES):
            obs, info = env.reset(seed=1000 + episode)
            while True:
                action, _ = model.predict(stats.normalize_obs(obs), deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
            if info["is_success"]:
                success += 1
            elif terminated:  # ended early, but not a success → left the table
                off_table += 1
            else:  # cut off by the time limit
                timeout += 1
        print(f"{model_name:<32} {success:>8} {off_table:>10} {timeout:>8}")
