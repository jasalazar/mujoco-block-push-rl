from pathlib import Path
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO
from push_env import make_env

HERE = Path(__file__).parent
MODEL_NAME = "ppo_friction_random_seed2_mem"
MEMORY_FRAMES = 4          # must match the model
FRICTION = 1.0             # 0.05 = ice ... 2.0 = rubber
LABEL = f"Slippery table (friction {str(FRICTION)})"
N_EPISODES = 5
SIZE = 1080                # square video, in pixels
FPS = 50                   # one frame per robot decision = real-time speed
HOLD_SECONDS = 0.6         # pause on the last frame of each episode
OUTPUT = HERE / "videos" / f"{MODEL_NAME}_friction{FRICTION}.mp4"

model = PPO.load(HERE / MODEL_NAME)
env = make_env((FRICTION, FRICTION), MEMORY_FRAMES)
sim = env.unwrapped  # the PushEnv inside the wrappers, which holds the MuJoCo model and data

# The renderer's picture size must fit inside MuJoCo's off-screen buffer
sim.model.vis.global_.offwidth = SIZE
sim.model.vis.global_.offheight = SIZE
renderer = mujoco.Renderer(sim.model, SIZE, SIZE)

camera = mujoco.MjvCamera()
camera.lookat[:] = [0.0, 0.0, 0.0]
camera.distance = 1.3
camera.elevation = -60     # degrees: looking down at an angle
camera.azimuth = 90

font = ImageFont.load_default(size=44)

"""This script runs different seeds and makes video recordings to post on social media."""

def frame(caption):
    renderer.update_scene(sim.data, camera=camera)
    picture = Image.fromarray(renderer.render())
    draw = ImageDraw.Draw(picture)
    draw.text((40, 36), LABEL, font=font, fill=(246, 244, 239))
    if caption:
        draw.text((40, 96), caption, font=font, fill=(232, 100, 44))
    return np.asarray(picture)


OUTPUT.parent.mkdir(exist_ok=True)
with imageio.get_writer(OUTPUT, fps=FPS, quality=8, macro_block_size=8) as video:
    for episode in range(N_EPISODES):
        obs, info = env.reset(seed=2000 + episode)
        video.append_data(frame(""))
        steps = 0
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            video.append_data(frame(""))
            if terminated or truncated:
                break
        result = "On target!" if info["is_success"] else "Missed"
        print(f"episode {episode}: {result} in {steps} steps")
        last = frame(result)
        for _ in range(int(HOLD_SECONDS * FPS)):
            video.append_data(last)

print(f"Saved {OUTPUT}")
