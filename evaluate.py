from pathlib import Path
import gymnasium as gym
from stable_baselines3 import PPO
from push_env import PushEnv

model = PPO.load(Path(__file__).parent / "ppo_push_rand")
env = gym.wrappers.TimeLimit(PushEnv(), max_episode_steps=250)
N_EPISODES = 100   # how many test episodes to run

successes = 0
for episode in range(N_EPISODES):
    obs, info = env.reset()
    steps = 0
    while True:
        action, _ = model.predict(obs, deterministic=True)  # its best move, no exploring
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        if terminated or truncated:
            break
    successes += info["is_success"]
    print(f"{episode = }: {'SUCCESS' if info["is_success"] else 'FAIL'} in {steps = }")

print(f"Success rate: {successes}/{N_EPISODES}")
