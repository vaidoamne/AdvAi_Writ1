from pathlib import Path

import gymnasium as gym
import numpy as np
import mujoco
from gymnasium import spaces


DEFAULT_XML = "A:/Adv Ai in Robotics/mujoco_menagerie/google_barkour_v0/scene.xml"

ACTUATED = [
"abduction_front_left","hip_front_left","knee_front_left",
"abduction_hind_left","hip_hind_left","knee_hind_left",
"abduction_front_right","hip_front_right","knee_front_right",
"abduction_hind_right","hip_hind_right","knee_hind_right",
    
]

class BarkourWalk(gym.Env):
    
    metadata = {"render_modes": ["human"], "render_fps" : 50}
     
    def __init__(
        self,
        xml_path = DEFAULT_XML,
        render_mode = None,
        sim_dt: float = 0.0004,
        frame_skip: int = 5,
        action_scale: float = 0.3,
        target_speed: float = 0.7,
        max_episode_steps: int = 2000,
        min_height: float = 0.1,
        reset_noise: float = 0.02,
    ):
        super().__init__()
        self.render_mode = render_mode
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.model.opt.timestep = sim_dt
        self.data = mujoco.MjData(self.model)
        self.frame_skip = frame_skip
        self.action_scale = action_scale
        self.target_speed = target_speed
        self.max_episode_steps = max_episode_steps
        self.min_height = min_height
        self.reset_noise = reset_noise
        self.dt = sim_dt * frame_skip
        
        jids = np.array([self.model.joint(n).id for n in ACTUATED])
        self.q_adr = self.model.jnt_qposadr[jids].copy()
        self.v_adr = self.model.jnt_dofadr[jids].copy()
        
        trn = self.model.actuator_trnid[:, 0]
        self.act_adr = np.array([int(np.where(trn == j)[0][0]) for j in jids])
        self.q_lo = self.model.jnt_range[jids, 0].copy()
        self.q_hi = self.model.jnt_range[jids, 1].copy()
        
        # max torque per actuator for the effort penalty
        fr = self.model.actuator_forcerange[self.act_adr]
        lim = self.model.actuator_forcelimited[self.act_adr].astype(bool)
        
        
        self.tau_max = np.where(lim, np.abs(fr).max(axis=1), 18.0)
        self.key_id = self.model.key("standing").id
        self.home_qpos =  self.model.key("standing").qpos.copy()
        self.home_q = self.home_qpos[self.q_adr].copy()
        self.home_height = float(self.home_qpos[2])
        
        self.action_space = spaces.Box(-1.0,1.0,shape = (12,), dtype=np.float32)
        obs_dim = 45
        self.observation_space = spaces.Box(-np.inf,np.inf,shape=(obs_dim,), dtype = np.float32)
        
        
        self._last_action = np.zeros(12)
        self._steps = 0
        self._viewer = None
        
    
    def _rotation(self):
        mat = np.zeros(9)
        mujoco.mju_quat2Mat(mat, self.data.qpos[3:7])
        return mat.reshape(3,3)
    
    def _get_obs(self):
        R = self._rotation()
        gravity_body = R.T @ np.array([0.0, 0.0, -1.0])
        lin_vel_body = R.T @ self.data.qvel[0:3] 
        ang_vel = self.data.qvel[3:6]
        
        q = self.data.qpos[self.q_adr] - self.home_q
        dq = self.data.qvel[self.v_adr]
        obs = np.concatenate([gravity_body, lin_vel_body, ang_vel, q, dq, self._last_action])
        return obs.astype(np.float32)
    
    
    def step(self, action):
        
        action = np.clip(np.asarray(action, dtype = np.float64), -1.0, 1.0)
        target = np.clip(self.home_q + self.action_scale * action, self.q_lo, self.q_hi)
        self.data.ctrl[self.act_adr] = target      # position actuator: ctrl = target angle

        effort = 0.0
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            effort += np.mean((self.data.actuator_force[self.act_adr] / self.tau_max) ** 2)
            
        effort /= self.frame_skip
        self._steps += 1
        
        obs = self._get_obs()
        gravity_body, lin_vel, ang_vel = obs[0:3], obs[3:6], obs[6:9]
        height = self.data.qpos[2]
        upright = -gravity_body[2]
        
        err = lin_vel[0] - self.target_speed
        r_vel = np.exp(-(err ** 2) / 0.25)
        r_alive = 0.3
        p_tilt = 2.5 * (gravity_body[0] ** 2 + 1.05 * gravity_body[1] ** 2 )
        p_drift = 1.4 * lin_vel[1] ** 2 + 0.2 * ang_vel[2] ** 2
        p_height = 15.0 * (height - 0.30) ** 2
        p_smooth = 0.03 * np.sum((action - self._last_action) ** 2)
        p_effort = 0.075 * effort
        reward = r_vel + r_alive - p_tilt - p_drift -p_height - p_smooth - p_effort
        
        
        terminated = bool(height < self.min_height or upright < 0.5 or not np.isfinite(obs).all())
        truncated = self._steps >= self.max_episode_steps
        self._last_action = action
        info = {"r_vel": r_vel, "p_tilt": p_tilt, "p_drift": p_drift, "p_height": p_height,
            "p_smooth": p_smooth, "p_effort": p_effort, "forward_speed": float(lin_vel[0]), "height": float(height)}
        if self.render_mode == "human":
            self.render()
        return obs, float(reward), terminated, truncated, info
    
    def render(self):
        if self.render_mode != "human":
            return None
        if self._viewer is None:
            import mujoco.viewer
            self._viewer = mujoco.viewer.launch_passive(self.model,self.data)
        self._viewer.sync()
        
    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        
    def reset(self, *, seed=None,options=None):
        super().reset(seed=seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.key_id)
        
        n = self.reset_noise
        self.data.qpos[self.q_adr] += self.np_random.uniform(-n, n, size = 12)
        self.data.qvel[:6] = self.np_random.uniform(-n, n, size = 6)
        self.data.ctrl[self.act_adr] = self.home_q
        mujoco.mj_forward(self.model, self.data)
        self._last_action = np.zeros(12)
        self._steps = 0
        return self._get_obs(),{}

