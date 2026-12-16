from pathlib import Path
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from push_env import PushEnv

HERE = Path(__file__).parent
MAX_STEPS = 250

def make_env():
    return gym.wrappers.TimeLimit(PushEnv(), max_episode_steps=MAX_STEPS)

# 4 copies of the environment --> 4 practice tables at once, so learning is faster
env = make_vec_env(make_env, n_envs=4, seed=0)

model = PPO("MlpPolicy", env, verbose=1, seed=0)
model.learn(total_timesteps=1_000_000)
model.save(HERE / "ppo_push_rand")
print(f"Saved to {HERE / 'ppo_push_rand.zip'}")
