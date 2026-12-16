import gymnasium as gym
from stable_baselines3.common.env_checker import check_env

from push_env import PushEnv

check_env(PushEnv())   # catches shape, type and API mistakes
print("check_env passed")

# The time limit: each episode ends after 250 decisions (5 seconds)
env = gym.wrappers.TimeLimit(PushEnv(), max_episode_steps=250)

obs, info = env.reset()  # seed=0)
print("first observation: ", obs.round(3))

total, steps = 0.0, 0
while True:
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())  # random sliders
    total += reward
    steps += 1
    if terminated or truncated:
        break
print(f"random episode: {steps} steps, total reward {total:.1f}, "
      f"{terminated = }, {truncated = }")
