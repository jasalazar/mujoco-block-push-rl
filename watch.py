import time
from pathlib import Path
import mujoco.viewer
from stable_baselines3 import PPO
from push_env import PushEnv

model = PPO.load(Path(__file__).parent / "ppo_friction_fixed_seed2")  # "ppo_push_rand")
env = PushEnv()
obs, info = env.reset()
steps = 0

with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
    while viewer.is_running():
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        viewer.sync()  # redraw the window
        time.sleep(env.frame_skip * env.model.opt.timestep)  # play at real-time speed

        if terminated or steps >= 250:
            print(f"{'SUCESS' if info['is_success'] else 'FAIL'} in {steps = }")
            time.sleep(1)
            obs, info = env.reset()
            steps = 0
