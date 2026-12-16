from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from push_env import make_env

HERE = Path(__file__).parent
TOTAL_TIMESTEPS = 1_000_000
SEEDS = [0, 1, 2]
MEMORY_FRAMES = 4   # how many recent snapshots the robot sees (1 = no memory)
SUFFIX = "_mem"     # added to every model name, so experiments don't overwrite each other

# Policy A trains on one friction value; policy B on a new random value every episode
SETUPS = {
    "fixed": (0.5, 0.5),
    "random": (0.1, 1.0),
}

for setup_name, friction_range in SETUPS.items():
    for seed in SEEDS:
        env = make_vec_env(lambda: make_env(friction_range, MEMORY_FRAMES), n_envs=4, seed=seed)
        model = PPO("MlpPolicy", env, verbose=0, seed=seed)
        print(f"Training {setup_name}, {seed = }")
        model.learn(total_timesteps=TOTAL_TIMESTEPS)

        model_path = HERE / f"ppo_friction_{setup_name}_seed{seed}{SUFFIX}"
        model.save(model_path)
        print(f"Saved {model_path.name}.zip")
