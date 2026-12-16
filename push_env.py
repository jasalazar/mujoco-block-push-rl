from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

SCENE_PATH = Path(__file__).parent / "scene.xml"
OFF_TABLE_PENALTY = 10  # default, an experiment can pass its own

class PushEnv(gym.Env):
    """A pusher must push a block onto a target on a flat table."""
    
    metadata = {"render_modes": []}

    def __init__(self, frame_skip: int = 10, friction_range=(0.5, 0.5), reward_type="distance",
                off_table_penalty=OFF_TABLE_PENALTY):
        self.model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
        self.data = mujoco.MjData(self.model)  # The simulation's current state

        # The robot decides every 10 physics steps = every 0.02 s (50 decisions per second)
        self.frame_skip = frame_skip
        self.friction_range = friction_range

        if reward_type not in ("progress", "distance"):
            raise ValueError(f"reward_type must be 'distance' or 'progress'. Got {reward_type!r}.")
        self.reward_type = reward_type
        self.off_table_penalty = off_table_penalty

        # Action: the 2 sliders, each between -1 and 1
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        # Observation: the 10 numbers
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(10,), dtype=np.float32)

        self.target_xy = self.model.site("target").pos[:2].copy()
        
        # Resolve ID once during setup
        self.pusher_id = self.model.body("pusher").id
        self.block_id = self.model.body("block").id

    def _get_obs(self) -> np.ndarray:

        obs_list = []
        # Accessing values using the id is preferrable and faster when building for RL
        obs_list.extend(self.data.xpos[self.pusher_id, :2])
        obs_list.extend(self.data.xpos[self.block_id, :2])
        obs_list.extend(self.target_xy)
        obs_list.extend([self.data.joint("pusher_x").qvel[0], self.data.joint("pusher_y").qvel[0]])
        obs_list.extend(self.data.joint("block_joint").qvel[:2])
        
        obs = np.array(obs_list, dtype=np.float32)
        return obs

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)  # put everything back where scene.xml placed it

        # Pick this episode's friction and apply it to BOTH surfaces
        # (MuJoCo uses the higher of the two, so changing only one may do nothing)
        friction = self.np_random.uniform(*self.friction_range)
        self.model.geom("table").friction[0] = friction
        self.model.geom("block_geom").friction[0] = friction

        # Random block position (x, y), each between -0.15 and 0.15
        rand_block_pos = self.np_random.uniform(-0.15, 0.15, size=2) 
        # Random target position (x, y), each between -0.35 and 0.35;
        # pick again until it's at least 0.15 m away from the block
        rand_target_pos = self.np_random.uniform(-0.35, 0.35, size=2)
        rand_dist_block_target = np.linalg.norm(rand_block_pos - rand_target_pos)
        while rand_dist_block_target < 0.15:
            rand_target_pos = self.np_random.uniform(-0.35, 0.35, size=2)
            rand_dist_block_target = np.linalg.norm(rand_block_pos - rand_target_pos)
            
        # Put the block there
        self.data.joint("block_joint").qpos[:2] = rand_block_pos
        # Move the target marker and update self.target_xy too, or the observation and reward
        # will still use the old target
        self.model.site("target").pos[:2] = rand_target_pos
        self.target_xy = rand_target_pos
        mujoco.mj_forward(self.model, self.data)  # recompute positions without moving time
        obs = self._get_obs()

        # Remember the starting distances, so step() can measure progress
        self.prev_dist_block_target = np.linalg.norm(self.target_xy - obs[2:4])
        self.prev_dist_pusher_block = np.linalg.norm(obs[2:4] - obs[:2])
        return obs, {}

    def step(self, action):
        self.data.ctrl[:] = np.clip(action, -1.0, 1.0)  # move the sliders
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
    
        # Rewards
        obs = self._get_obs()
        
        # 1. Pull positions out of obs (hint: which slots hold the pusher and the block?)
        pusher_xy = obs[:2]
        block_xy = obs[2:4]

        # 2. Two distances
        dist_block_target = np.linalg.norm(self.target_xy - block_xy)
        dist_pusher_block = np.linalg.norm(block_xy - pusher_xy)

        if self.reward_type == "distance":
            # Every step costs the remaining distances (the taxi meter)
            reward = -1 * dist_block_target - 0.5 * dist_pusher_block
        elif self.reward_type == "progress":
            # Progress = how much closer than last step (positive = closer, negative = farther)
            progress_block = self.prev_dist_block_target - dist_block_target
            progress_pusher = self.prev_dist_pusher_block - dist_pusher_block
            reward = 10 * progress_block + 5 * progress_pusher

        # Remember these distances for the next step
        self.prev_dist_block_target = dist_block_target
        self.prev_dist_pusher_block = dist_pusher_block

        # 4. End conditions
        terminated = success = truncated = False
        if dist_block_target < 0.05:
            reward += 10
            terminated = success = True
        elif np.any(np.abs(block_xy) > 0.5):
            reward -= self.off_table_penalty
            terminated = True
        
        return obs, float(reward), terminated, truncated, {"is_success": success}

def make_env(friction_range=(0.5, 0.5), memory_frames=1, max_steps=250, **env_kwargs):
    """A PushEnv with the time limit and, if memory_frames > 1, the last few snapshots stacked."""
    env = gym.wrappers.TimeLimit(PushEnv(friction_range=friction_range,**env_kwargs), max_episode_steps=max_steps)
    if memory_frames > 1:
        env = gym.wrappers.FrameStackObservation(env, stack_size=memory_frames)
        env = gym.wrappers.FlattenObservation(env)  # e.g. 4 snapshots x 10 numbers -> one list of 40
    return env


