from pathlib import Path
from stable_baselines3 import PPO
from push_env import make_env

HERE = Path(__file__).parent
N_EPISODES = 100
FRICTION = 0.5
SEEDS = [0, 1, 2]
SETUPS = ["fixed", "random"]
MEMORY_FRAMES = 4   # must match training
SUFFIX = "_mem"     # which set of models to check

print(f"friction {FRICTION}, {N_EPISODES} episodes per model")
print(f"{'model':<32} {'success':>8} {'off-table':>10} {'timeout':>8}")

for name in SETUPS:
    for seed in SEEDS:
        model_name = f"ppo_friction_{name}_seed{seed}{SUFFIX}"
        model = PPO.load(HERE / model_name)
        env = make_env((FRICTION, FRICTION), MEMORY_FRAMES)
        success = off_table = timeout = 0
        for episode in range(N_EPISODES):
            obs, info = env.reset(seed=1000 + episode)
            while True:
                action, _ = model.predict(obs, deterministic=True)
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
