import time
from pathlib import Path
import mujoco.viewer
from stable_baselines3 import PPO
from push_env import make_env

MEMORY_FRAMES = 4  # must match the model
FRICTION = 0.1  # try 0.05 (ice) up to 2.0 (rubber)

model = PPO.load(Path(__file__).parent / "ppo_friction_random_seed2_mem")
env = make_env((FRICTION, FRICTION), MEMORY_FRAMES)
sim = env.unwrapped  # the PushEnv inside the wrappers, which holds the MuJoCo model and data

obs, info = env.reset()
steps = 0

with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
    while viewer.is_running():
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        viewer.sync()  # redraw the window
        time.sleep(sim.frame_skip * sim.model.opt.timestep)  # play at real-time speed

        if terminated or truncated:
            print(f"{'SUCCESS' if info['is_success'] else 'FAIL'} in {steps = }")
            time.sleep(1)
            obs, info = env.reset()
            steps = 0
