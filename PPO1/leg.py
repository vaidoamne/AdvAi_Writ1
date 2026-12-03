import gymnasium as gym
import mujoco
import numpy as np
import mujoco.viewer
from gymnasium import spaces
from dataclasses import dataclass, field

DEFAULT_XML = "A:/Adv Ai in Robotics/AdvAiWrit1/assets/testscene.xml"

ACTUATED = ("hip", "knee")

#?the 5 push directions as angles in the x-z plane: 0 deg = straight up (+z),
#?-90 deg = from the left (+x), +90 deg = from the right (-x), +/-45 deg between
PUSH_ANGLES = np.deg2rad([0, -90, 90, -45, 45])
MAX_PUSH = 15.0                 #?N, upper bound of the random push magnitude
PUSH_TIME = (0.2, 1.0)         #?s, random push duration range
POSE_TOL = 0.3                 #?rad, per-joint tolerance for "recovered to home"
STOP_SPEED = 0.05              #?rad/s, below this a joint counts as stopped
STARTING, COMPRESSED, RECOVERED = range(3)


@dataclass
class _Episode:
    """Per-episode state. One object instead of loose attributes, so every field
    is created in exactly one place (reset) and cannot drift out of sync."""

    start_q: np.ndarray        #?home pose = the joint angles this episode starts in
    force: np.ndarray          #?world-frame push vector applied to the fingertip
    push_steps: int            #?number of env steps the push lasts
    tip_z0: float              #?fingertip height at reset (termination reference)
    prev_dq: np.ndarray        #?previous-step joint velocities
    prev_action: np.ndarray = field(default_factory=lambda: np.zeros(2))
    work: np.ndarray = field(default_factory=lambda: np.zeros(3))
    t: int = 0                 #?env steps taken this episode
    still: int = 0             #?consecutive post-push steps stuck away from home
    stage: int = STARTING
    excess: float = 0.0        #?running recovery-vs-push effort excess


class LegSuspension(gym.Env):

    metadata = {"render_modes": ["human"], "render_fps": 100}

    def __init__(
        self,
        xml_path=DEFAULT_XML,
        render_mode=None,
        sim_dt: float = 5e-4,
        frame_skip: int = 20,
        max_episode_steps: int = 1000,
        reset_noise: float = 0.02,
        #! task specific
        #??
        #??
        #??
        max_response_time: float = 5,
        target_speed: float = 0.7,
        action_scale: float = 0.3,
        max_height: float = 0.18,
        target_response_speed: float = 0.4,
    ):

        super().__init__()
        self.render_mode = render_mode
        #?? setting up the robot
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        #?? setting up the environment
        self.frame_skip = frame_skip
        self.model.opt.timestep = sim_dt
        self.dt = sim_dt * frame_skip
        self.max_episode_steps = max_episode_steps
        self.reset_noise = reset_noise
        self.action_scale = action_scale

        #?? reward configuration parameters
        ###?*here we set the max response time which
        ###?*represents the amount of time the robot
        ###?*has to start recovery
        ###?*
        ###?*
        ###?*max height refers to how compressed the leg
        ###?*is allowed to get
        ###?*
        ###?*target response speed refers to the ideal time to
        ###?*recovered ( initial position )
        self.max_response_time = max_response_time
        self.max_height = max_height
        self.target_response_speed = target_response_speed
        self.target_speed = target_speed

        ###* configuring the joints, limits
        jids = [self.model.joint(n).id for n in ACTUATED]
        self.q_adr = self.model.jnt_qposadr[jids]
        self.v_adr = self.model.jnt_dofadr[jids]
        self.jnt_range = self.model.jnt_range[jids]
        self.tip_id = self.model.body("fingertip").id

        ###* action space is formed by 2 joints with the range -1 1 for the action
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        obs_dim = 8
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(obs_dim,), dtype=np.float32
        )

        #?reward-term weights, all 1.0 by default (tune these, not the formulas)
        self.w = dict(
            r_recovery = 1.0,
            r_response_time = 0.3,
            p_proportionality = 0.3,
            p_energy_use = 0.1,
            p_smoothness = 0.01,
            p_alive = 0.5
        )
        self.ep = None
        self._viewer = None

    def _get_obs(self):
        #?8-D observation:
        #?  [0] hip angle          [1] knee angle            (rad)
        #?  [2] hip velocity       [3] knee velocity         (rad/s)
        #?  [4] fingertip x        [5] fingertip z           (m, world frame)
        #?  [6] hip start angle    [7] knee start angle      (rad, this episode's home pose)
        return np.concatenate([
            self.data.qpos[self.q_adr],
            self.data.qvel[self.v_adr],
            self.data.xpos[self.tip_id, [0, 2]],
            self.ep.start_q,
        ]).astype(np.float32)

    def step(self, action):
        ep = self.ep

        #?Command the joints and advance the sim. The actuators are <position>
        #?servos, so ctrl is a target ANGLE (rad): home pose plus the scaled action.
        #?MuJoCo clamps ctrl to the XML ctrlrange, so no np.clip is needed here.
        #?The push acts on the fingertip only while inside the push window.
        self.data.ctrl[:] = action
        self.data.xfrc_applied[self.tip_id, :3] = ep.force * (ep.t < ep.push_steps)
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        ep.t += 1


        #?Read back the state and derive the two flags the rest of step() needs.
        obs = self._get_obs()
        q, dq, tip_z = obs[:2], obs[2:4], obs[5]
        dev = np.abs(q - ep.start_q)              #?per-joint distance from home
        after = ep.t >= ep.push_steps             #?True once the push has finished
        home = np.all(dev <= POSE_TOL)            #?both joints back within 0.3 rad


        #?Stuck timer and the 3-stage machine. `still` counts consecutive post-push
        #?steps that are stationary AND away from home; it resets to 0 the instant
        #?any of those conditions fails (the boolean multiply does the reset).
        ep.still = (ep.still + 1) * (after and not home and np.all(np.abs(dq) < STOP_SPEED))
        prev = ep.stage
        if prev == STARTING and after and not home:
            ep.stage = COMPRESSED
        elif prev == COMPRESSED and home:
            ep.stage = RECOVERED


        #?Reward terms (penalties are already negative, so reward is a plain sum).
        #
        #?work[] is indexed by stage; it is length 3 only so that stage == RECOVERED
        #?stays a valid index. Each step adds sum(|angle-change * velocity|) over the
        #?joints, an effort proxy. p_proportionality then penalises the episode's
        #?final excess of COMPRESSED-phase effort over STARTING-phase effort (the
        #?telescoping -(excess - prev_excess) sums to -excess_final), i.e. spending
        #?more effort to recover than the push itself delivered.
        ep.work[prev] += np.sum(np.abs((q - ep.start_q) * dq))
        excess = max(0.0, ep.work[COMPRESSED] - ep.work[STARTING])
        terms = {
            #?grows toward 1 as both joints approach home; mean of (1 - deviation
            #?normalised by each joint's range). Paid every step after the push.
            "r_recovery": after * (1 - np.mean(dev / np.ptp(self.jnt_range, axis=1))),
            #?paid once, on the COMPRESSED->home step: +1 for recovering, +2 more if
            #?done within target_response_speed (0.4 s) of the push ending.
            #?Net payout is therefore 0 (not that step), 1 (slow) or 3 (fast).
            "r_response_time": (prev == COMPRESSED and home)
            * (1 + 2 * ((ep.t - ep.push_steps) * self.dt < self.target_response_speed)),
            "p_proportionality": -(excess - ep.excess),
            #?squared step-to-step velocity change, gated off during the push so the
            #?disturbance itself is not charged as the robot's own energy use.
            "p_energy_use": -after * np.sum((dq - ep.prev_dq) ** 2),
            #?squared change in commanded action, discourages twitchy control.
            "p_smoothness": -np.sum((action - ep.prev_action) ** 2),
            # flat per-step cost of being alive, pressures a quick recovery.
            "p_alive": -0.2,
        }


        #?Carry state forward and combine the weighted terms.
        ep.excess = excess
        ep.prev_dq, ep.prev_action = dq, np.array(action)
        reward = sum(self.w[k] * v for k, v in terms.items())


        #?End conditions: terminate if the fingertip rises more than max_height above
        #?its reset height (one-sided, upward only), or if it has been stuck for 5 s
        #?(max_response_time / dt = 500 steps). Truncate at the episode step limit.
        terminated = bool(
            tip_z - ep.tip_z0 > self.max_height
            or ep.still >= self.max_response_time / self.dt
        )
        truncated = ep.t >= self.max_episode_steps
        info = {"stage": ep.stage, **terms}


        if self.render_mode == "human":
            self.render()
        return obs, float(reward), terminated, truncated, info

    def render(self):
        if self.render_mode != "human":
            return None
        if self._viewer is None:
            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self._viewer.sync()

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        #?mj_resetData clears qpos/qvel, the applied force and ctrl back to defaults.
        mujoco.mj_resetData(self.model, self.data)


        #?Randomise the home pose over the full joint range, add small noise to the
        #?live state, then forward-kinematics so xpos (the fingertip) is valid.
        n = self.reset_noise
        start_q = self.np_random.uniform(*self.jnt_range.T)
        self.data.qpos[self.q_adr] = start_q + self.np_random.uniform(-n, n, size=2)
        self.data.qvel[self.v_adr] = self.np_random.uniform(-n, n, size=2)
        mujoco.mj_forward(self.model, self.data)


        #?Sample this episode's push: one of the 5 directions, a magnitude in
        #?[5, MAX_PUSH] N, and a duration in PUSH_TIME converted to whole env steps.
        th = self.np_random.choice(PUSH_ANGLES)
        force = self.np_random.uniform(5, MAX_PUSH) * np.array([-np.sin(th), 0.0, np.cos(th)])
        push_steps = round(self.np_random.uniform(*PUSH_TIME) / self.dt)


        #?start_q is stored noise-free: it is both the control target (home) and the
        #?reference the recovery reward compares against.
        self.ep = _Episode(
            start_q, force, push_steps,
            self.data.xpos[self.tip_id, 2], self.data.qvel[self.v_adr],
        )
        return self._get_obs(), {"stage": STARTING}