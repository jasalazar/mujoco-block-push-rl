from pathlib import Path
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
from push_env import PushEnv

HERE = Path(__file__).parent
MAX_STEPS = 250
TOTAL_TIMESTEPS = 1_000_000
SEEDS = [0, 1, 2]

# Policy A trains on one friction value; policy B on a new random value every episode
SETUPS = {
    "fixed": (0.5, 0.5),
    "random": (0.1, 1.0)
}

for setup_name, friction_range in SETUPS.items():
    for seed in SEEDS:
        def make_env():
            return gym.wrappers.TimeLimit(
                PushEnv(friction_range=friction_range), max_episode_steps=MAX_STEPS
            )

        env = VecNormalize(make_vec_env(make_env, n_envs=4, seed=seed))  # rescale observations and rewards
        model = PPO("MlpPolicy", env, verbose=0, seed=seed)
        print(f"Training {setup_name}, {seed = }")
        model.learn(total_timesteps=TOTAL_TIMESTEPS)

        model_path = HERE / f"ppo_friction_{setup_name}_seed{seed}_norm"
        model.save(model_path)
        env.save(HERE / f"ppo_friction_{setup_name}_seed{seed}_norm_stats.pkl")  # the scaling, needed to evaluate
        print(f"Saved {model_path.name}.zip")
