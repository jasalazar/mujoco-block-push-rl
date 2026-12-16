import mujoco
from pathlib import Path

SCENE_PATH = Path(__file__).parent / "scene.xml"
#model = mujoco.MjModel.from_xml_path("scene.xml")  # the "blueprint": fixed properties
model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))  # the "blueprint": fixed properties
data = mujoco.MjData(model)  # the "state": positions, velocities, time

print(f"Block mass: {model.body('block').mass[0]}")

# Push straight along +x at full force for 2 seconds of simulated time
data.ctrl[:] = [1.0, 0.0]
for step in range(1000):
    mujoco.mj_step(model, data)
    if step % 200 == 0:
        pusher_x = data.body("pusher").xpos[0]
        block_x = data.body("block").xpos[0]
        print(f"t={data.time:.2f}s  pusher x={pusher_x:.3f}  block x={block_x:.3f}")
