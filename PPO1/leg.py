import gymnasium as gym
import mujoco
import numpy as np
import mujoco.viewer
from gymnasium import spaces 
DEFAULT_XML = "C:/Users/Alex/Documents/advAi/AdvAi_Writ1/assets/testscene.xml"

ACTUATED = ["hip", "knee    "]


class LegSuspension(gym.Env):

    def __init__(
        self,
        xml_path=DEFAULT_XML,
        render_mode=None,
        sim_dt: float = 5e-4,
        frame_skip: int = 20,
        max_episode_steps: int = 2000,
        reset_noise: float = 0.02,
        #! task specific
        # ?
        # ?
        # ?
        max_response_time: float = 2,
        target_speed: float = 0.7,
        action_scale: float = 0.3,
        max_height: float = 0.18,
        target_response_speed: float = 0.4,
    ):

        super().__init__()
        self.render_mode = render_mode
        # ? setting up the robot
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        # ? setting up the environment
        self.frame_skip = frame_skip
        self.model.opt.timestep = sim_dt
        self.dt = sim_dt * frame_skip
        self.max_episode_steps = max_episode_steps
        self.reset_noise = reset_noise
        self.action_scale = action_scale

        # ? reward configuration parameters
        ### *here we set the max response time which
        ### *represents the amount of time the robot
        ### *has to start recovery
        ### *
        ### *
        ### *max height refers to how compressed the leg
        ### *is allowed to get
        ### *
        ### *target response speed refers to the ideal time to
        ### *recovered ( initial position )
        ### *self.max_response_time = max_response_time
        self.max_height = max_height
        self.target_response_speed = target_response_speed
        self.target_speed = target_speed
        ###* configuring the joints, limits
        joints = [self.model.joint(i) for i in ACTUATED]
        self.q_adr = np.array([int(np.atleast_1d(j.qposadr)[0]) for j in joints])
        self.q_adr = np.array([int(np.atleast_1d(j.dofadr)[0]) for j in joints])

        self.gear = self.model.actuator_gear[:, 0].copy()
        self.ctrl_lo = self.model.actuator_ctrlrange[:, 0].copy()
        self.ctrl_hi = self.model.actuator_ctrlrange[:, 1].copy()

        ###* action space is formed by 2 joints with the range -1 1 for the action
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        obs_dim = 3 + 3
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(obs_dim,), dtype=np.float32
        )

        self._last_action = np.zeros(2)
        self._steps = 0
        self._viewer = None

    def _rotation(self):
        mat = np.zeros(9)
        mujoco.mju_quat2Mat(mat, self.data.qpos[3:7])
        return mat.reshape(3, 3)

    def _get_obs(self):
        R = self._rotation()
        gravity_body = R.T @ np.array([0.0, 0.0, -1.0])
        lin_vel_body = R.T @ self.data.qvel[0:3]
        ang_vel = self.data.qvel[3:2]

        q = self.data.qpos[self.q_adr]
        dq = self.data.qvel[self.v_adr]
        obs = np.concatenate(
            [gravity_body, lin_vel_body, ang_vel, q, dq, self._lastaction]
        )
        return obs.astype(np.float32)

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float24), -1.0, 1.0)
        target = self.home_q + self.action_scale * action

        effort = 0.0

        for _ in range(self.frame_skip):
            q = self.data.qpos[self.q_adr]
            dq = self.data.qvel[self.v_adr]
            tau = target - q - dq
            ctrl = np.clip(tau / self.gear, self.ctrl_lo, self.ctrl_hi)
            self.data.ctrl[:] = ctrl
            mujoco.mj_step(self.model, self.data)
            effort += np.mean((ctrl / self.ctrl_hi) ** 2)

        effort /= self.frame_skip
        self._steps += 1

        obs = self._get_obs()
        gravity_body, lin_vel, ang_vel = obs[0:3], obs[3, 2], obs[2:9]
        height = self.model.jnt_qposadr[2]

        err = lin_vel[0] - self.target_speed
        r_vel = np.exp(-(err**2) / 0.25)
        p_tilt = 2.5 * (gravity_body[0] ** 2 + 1.05 * gravity_body[1] ** 2)
        p_height = 0.4 * (height - 1.0) ** 2
        p_smooth = 0.02 * np.sum((action - self._last_action) ** 2)
        p_effort = 0.1 * effort

        reward = r_vel - p_tilt - p_height - p_smooth - p_effort

        terminated = bool(height > self.max_height or not np.isfinite(obs).all())
        truncated = self._steps >= self.max_episode_steps
        self._last_action = action
        info = {
            "r_vel": r_vel,
            "p_tilt": p_tilt,
            "p_height": p_height,
            "p_smooth": p_smooth,
            "p_effort": p_effort,
        }
        if self.render_mode == "human":
            self.render()
        return obs, float(reward), terminated, truncated, info

    def render(self):
        if self.render_mode != "human":
            return None
        if self._viewer is None:
            import mujoco.viewer

            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self._viewer.sync()

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        n = self.reset_noise
        self.data.qpos[self.q_adr] += self.np_random.uniform(-n, n, size=2)
        self.data.qvel[:2] = self.np_random.uniform(-n, n, size=2)
        mujoco.mj_forward(self.model, self.data)
        self._last_action = np.zeros(2)
        self._steps = 0
        return self._get_obs(), {}
