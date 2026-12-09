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

PUSH_ANGLES = np.deg2rad(np.linspace(-90.,90.,360))
#PUSH_ANGLES = np.deg2rad([0, 0, 0, 0, 0])
MIN_PUSH = 25.0                 #?N, lower bound of the random push magnitude
MAX_PUSH = 30.0                 #?N, upper bound of the random push magnitude
PUSH_TIME = (0.1, 1.5)         #?s, random push duration range
POSE_TOL = 0.2                 #?rad, per-joint tolerance for "recovered to home"
STOP_SPEED = 0.1              #?rad/s, below this a joint counts as stopped
MIN_RETURN_ENERGY = 0.1        #?J, motor energy needed after the push for a return to count
STARTING, COMPRESSED, RECOVERED = range(3)

#?names of the observation entries, in _get_obs order; info["obs"] uses them as keys
OBS_NAMES = (
    "hip_angle", "knee_angle", "hip_velocity", "knee_velocity", "tip_x", "tip_z",
    "hip_start", "knee_start", "motor_energy", "push_energy", "pushing",
    "time_since_start", "time_since_push", "energy_since_push",
)

#?displacement reward: paid while the push acts, for a fingertip rise inside this band
#?above its home height, peaking at the band midpoint (0.10 m) with an exponential kernel
DISPLACE_BAND = (0.075, 0.125) #?m above the home fingertip height
DISPLACE_SIGMA = 0.0125        #?m, kernel width; the band edges get exp(-4) = 2% of the peak
OVERSHOOT_SCALE = 0.025        #?m, growth length of the exponential penalty above the band
HEIGHT_PENALTY = 15.0          #?paid once when the fingertip rises past max_height
TIMEOUT_PENALTY = 0.2          #?paid once when the episode times out or the leg gets stuck

#?push arrow: length is proportional to force (5-15 N -> 0.10-0.30 m), head on the
#?fingertip surface; colour runs through these stops, evenly spaced from MIN_PUSH to MAX_PUSH
ARROW_SCALE = 0.02             #?m of arrow per N
ARROW_WIDTH = 0.01             #?m, shaft radius
ARROW_COLORS = np.array([      #?blue -> green -> yellow -> orange -> red
    [0, 0, 1], [0, 1, 0], [1, 1, 0], [1, 0.5, 0], [1, 0, 0],
])
#?ghost fingertip at the home position: blue while running, then red (failed) or green (recovered)
GHOST_RUNNING, GHOST_FAILED, GHOST_RECOVERED = np.array(
    [[0, 0, 1, 0.3], [1, 0, 0, 0.3], [0, 1, 0, 0.3]], dtype=np.float32,
)


@dataclass
class _Episode:
    """Per-episode state. One object instead of loose attributes, so every field
    is created in exactly one place (reset) and cannot drift out of sync."""

    start_q: np.ndarray        #?home pose = the joint angles this episode starts in
    force: np.ndarray          #?world-frame push vector applied to the fingertip
    push_steps: int            #?number of env steps the push lasts
    home_tip: np.ndarray       #?fingertip position at the home pose (ghost + height ref)
    prev_action: np.ndarray = field(default_factory=lambda: np.zeros(2))
    motor_energy: float = 0.0  #?J, sum of |joint torque * angle change| so far
    push_energy: float = 0.0   #?J, net work the push has done on the fingertip so far
    return_energy: float = 0.0 #?J, motor energy spent since the push ended
    excess: float = 0.0        #?J, motor energy beyond the push energy (floored at 0)
    t: int = 0                 #?env steps taken this episode
    still: int = 0             #?consecutive post-push steps stuck away from home
    stage: int = STARTING
    done: bool = False         #?episode has terminated or truncated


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
        max_response_time: float = 5,
        max_height: float = 0.2,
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

        #?? episode-end parameters
        ###?*max response time: how long the leg may sit still away from home
        ###?*after the push before the episode ends as "stuck"
        ###?*
        ###?*max height: how far the fingertip may rise above its home height
        ###?*(how compressed the leg may get) before the episode ends as a failure
        self.max_response_time = max_response_time
        self.max_height = max_height

        ###* configuring the joints, limits
        jids = [self.model.joint(n).id for n in ACTUATED]
        self.q_adr = self.model.jnt_qposadr[jids]
        self.v_adr = self.model.jnt_dofadr[jids]
        self.jnt_range = self.model.jnt_range[jids]
        self.tip_id = self.model.body("fingertip").id
        self.tip_geom = self.model.geom("fingertip").id

        ###* action space is formed by 2 joints with the range -1 1 for the action
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(len(OBS_NAMES),), dtype=np.float32
        )

        #?Reward weights; every term in step() is unweighted, these set its scale.
        #?r_target follows Wiberg et al. (2023): k_tar = 5% of the maximum undiscounted
        #?return. Nominal maximum here: r_displacement 0.8 x 100 push steps (1 s) = 80,
        #?plus r_progress 0.1 x 100 Hz x 2.8 rad (largest joint-space distance) = 28,
        #?so about 108, and 5% of that is about 5.
        self.w = dict(
            r_displacement=0.8,
            r_progress=0.1,
            r_target=5.0,
            p_proportionality=0.2,
            p_overshoot=1.0,
            p_smoothness=0.02,
            p_alive=0.1,
            p_failure=1.0,
        )
        self.ep = None
        self._viewer = None

    def _get_obs(self):
        #?14-D observation:
        #?  [0] hip angle          [1] knee angle            (rad)
        #?  [2] hip velocity       [3] knee velocity         (rad/s)
        #?  [4] fingertip x        [5] fingertip z           (m, world frame)
        #?  [6] hip start angle    [7] knee start angle      (rad, this episode's home pose)
        #?  [8] motor energy used so far   [9] push energy received so far   (J)
        #?  [10] 1 if the push acted during the last step, else 0 (what a force sensor reports)
        #?  [11] time since the episode started   [12] time since the push ended   (s)
        #?  [13] energy since push: motor energy spent since the push ended (J); a return
        #?       only counts as recovered once this reaches MIN_RETURN_ENERGY
        ep = self.ep
        return np.concatenate([
            self.data.qpos[self.q_adr],
            self.data.qvel[self.v_adr],
            self.data.xpos[self.tip_id, [0, 2]],
            ep.start_q,
            [
                ep.motor_energy, ep.push_energy,
                0 < ep.t <= ep.push_steps,
                ep.t * self.dt, max(0, ep.t - ep.push_steps) * self.dt,
                ep.return_energy,
            ],
        ]).astype(np.float32)

    def step(self, action):
        ep = self.ep

        #?Command the motors and advance the sim. The actuators are torque <motor>s
        #?with gear 6, so ctrl in [-1, 1] is a joint torque of +/-6 N m. MuJoCo
        #?clamps ctrl to the XML ctrlrange, so no np.clip is needed here. The push
        #?acts on the fingertip only while inside the push window. mj_step leaves body
        #?positions one substep behind qpos, so mj_kinematics refreshes them.
        pushing = ep.t < ep.push_steps
        q_prev = self.data.qpos[self.q_adr].copy()
        com_prev = self.data.xipos[self.tip_id].copy()
        self.data.ctrl[:] = action
        self.data.xfrc_applied[self.tip_id, :3] = ep.force * pushing
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        mujoco.mj_kinematics(self.model, self.data)
        ep.t += 1


        #?Read back the state and derive the flags the rest of step() needs.
        q, dq = self.data.qpos[self.q_adr], self.data.qvel[self.v_adr]
        rise = self.data.xpos[self.tip_id, 2] - ep.home_tip[2]  #?fingertip height above home
        dev = np.abs(q - ep.start_q)              #?per-joint distance from home
        after = ep.t >= ep.push_steps             #?True once the push has finished
        home = np.all(dev <= POSE_TOL)            #?both joints back within 0.3 rad


        #?Energy over this step. Motor torque and push force are constant across the
        #?step, so torque * angle change and force * displacement are its exact work.
        #?The push acts at the body's centre of mass (xipos), so that is the point
        #?whose displacement counts. drive is the motors' work beyond carrying the leg
        #?(qfrc_bias = gravity and Coriolis): positive means the motors moved the leg themselves.
        torque = self.data.qfrc_actuator[self.v_adr]
        step_energy = np.sum(np.abs(torque * (q - q_prev)))
        ep.motor_energy += step_energy
        ep.return_energy += (not pushing) * step_energy
        ep.push_energy += self.data.xfrc_applied[self.tip_id, :3] @ (self.data.xipos[self.tip_id] - com_prev)
        drive = (torque - self.data.qfrc_bias[self.v_adr]) @ (q - q_prev)


        #?Stuck timer and the 3-stage machine. `still` counts consecutive post-push
        #?steps that are stationary AND away from home; it resets to 0 the instant
        #?any of those conditions fails (the boolean multiply does the reset).
        #?Reaching home only counts as RECOVERED if the motors brought the leg back:
        #?they must have spent MIN_RETURN_ENERGY since the push ended, so a leg
        #?that falls home under gravity alone (zero action) does not count.
        ep.still = (ep.still + 1) * (after and not home and np.all(np.abs(dq) < STOP_SPEED))
        if ep.stage == STARTING and after and not home:
            ep.stage = COMPRESSED
        elif ep.stage == COMPRESSED and home and ep.return_energy >= MIN_RETURN_ENERGY:
            ep.stage = RECOVERED


        #?End conditions. Recovering ends the episode (as reaching the target does
        #?in Wiberg et al. 2023). Failures: the fingertip rises more than max_height
        #?above home (HEIGHT_PENALTY), or the leg is stuck for max_response_time
        #?(5 s = 500 steps) or runs out of time (TIMEOUT_PENALTY).
        too_high = rise > self.max_height
        stuck = ep.still >= self.max_response_time / self.dt
        terminated = bool(ep.stage == RECOVERED or too_high or stuck)
        truncated = ep.t >= self.max_episode_steps
        ep.done = terminated or truncated
        if too_high:
            failure = HEIGHT_PENALTY
        elif ep.done and ep.stage != RECOVERED:
            failure = TIMEOUT_PENALTY
        else:
            failure = 0.0


        #?Reward terms (penalties are already negative, so reward is a plain sum).
        yielding = drive <= 0 or np.all(np.abs(dq) < STOP_SPEED)
        in_band = DISPLACE_BAND[0] <= rise <= DISPLACE_BAND[1]
        d_prev = np.linalg.norm(q_prev - ep.start_q)
        d = np.linalg.norm(q - ep.start_q)
        excess = max(0.0, ep.motor_energy - ep.push_energy)
        terms = {
            #?up to 1 while the push acts and the fingertip rise is inside the band,
            #?peaking at the band midpoint. Paid only if the motors are not driving
            #?the leg there themselves: they yield, resist, or the leg is still.
            "r_displacement": pushing * in_band * yielding
            * np.exp(-((rise - np.mean(DISPLACE_BAND)) / DISPLACE_SIGMA) ** 2),
            #?Wiberg et al. (2023) progress term: rate of approach to home,
            #?(d_prev - d) * control frequency, in rad/s; once the push has stopped,
            #?and only on steps where the motors do work (none under zero action).
            "r_progress": (not pushing) * (step_energy > 0) * (d_prev - d) / self.dt,
            #?Wiberg et al. (2023) one-off target bonus, paid on the step the leg
            #?recovers; that step also ends the episode.
            "r_target": float(ep.stage == RECOVERED),
            #?motor energy spent beyond the energy the push put in. The change in
            #?the running excess telescopes, so the episode total is -excess_final.
            "p_proportionality": -(excess - ep.excess),
            #?exponential penalty for rising above the band: 0 at the band top, 1 at
            #?max_height, so the leg learns to brake before the hard limit.
            "p_overshoot": -min(1.0, np.expm1(max(0.0, rise - DISPLACE_BAND[1]) / OVERSHOOT_SCALE)
                                / np.expm1((self.max_height - DISPLACE_BAND[1]) / OVERSHOOT_SCALE)),
            #?squared change in commanded action, discourages twitchy control.
            "p_smoothness": -np.sum((action - ep.prev_action) ** 2),
            #?flat per-step cost: -0.2 x weight 0.1 = -0.02 per step (-20 over 10 s).
            "p_alive": -0.2,
            "p_failure": -failure,
        }


        #?Carry state forward and combine the weighted terms. info carries every
        #?term raw and weighted (the weighted ones sum to the reward) and the
        #?observation by name, for logging.
        ep.excess = excess
        ep.prev_action = np.array(action)
        weighted = {k: float(self.w[k] * v) for k, v in terms.items()}
        obs = self._get_obs()
        info = {
            "stage": ep.stage,
            "reward": weighted,
            "reward_raw": {k: float(v) for k, v in terms.items()},
            "obs": dict(zip(OBS_NAMES, obs.tolist())),
        }


        if self.render_mode == "human":
            self.render()
        return obs, sum(weighted.values()), terminated, truncated, info

    def render(self):
        if self.render_mode != "human":
            return None
        if self._viewer is None:
            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)

        #?Rebuild the overlay every frame: geom 0 is the ghost fingertip at home,
        #?geom 1 the push arrow, present only while step() applies the force.
        ep, scn = self.ep, self._viewer.user_scn
        radius = self.model.geom_size[self.tip_geom, 0]
        if not ep.done:
            ghost_rgba = GHOST_RUNNING
        elif ep.stage == RECOVERED:
            ghost_rgba = GHOST_RECOVERED
        else:
            ghost_rgba = GHOST_FAILED
        mujoco.mjv_initGeom(
            scn.geoms[0], mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([radius, 0, 0]), ep.home_tip, np.eye(3).ravel(), ghost_rgba,
        )
        scn.ngeom = 1

        force = self.data.xfrc_applied[self.tip_id, :3]
        magnitude = np.linalg.norm(force)
        if magnitude > 0:
            #?the head stops on the sphere surface, on the side the push comes from
            head = self.data.geom_xpos[self.tip_geom] - radius * force / magnitude
            stops = np.linspace(MIN_PUSH, MAX_PUSH, len(ARROW_COLORS))
            rgb = [np.interp(magnitude, stops, channel) for channel in ARROW_COLORS.T]
            mujoco.mjv_initGeom(
                scn.geoms[1], mujoco.mjtGeom.mjGEOM_ARROW,
                np.zeros(3), np.zeros(3), np.zeros(9), np.array([*rgb, 1], dtype=np.float32),
            )
            mujoco.mjv_connector(
                scn.geoms[1], mujoco.mjtGeom.mjGEOM_ARROW, ARROW_WIDTH,
                head - ARROW_SCALE * force, head,
            )
            scn.ngeom = 2
        self._viewer.sync()

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        #?mj_resetData clears qpos/qvel, the applied force and ctrl back to defaults.
        mujoco.mj_resetData(self.model, self.data)


        #?Randomise the home pose over the full joint range and record where the
        #?fingertip sits in it (noise-free), then add small noise to the live state
        #?and run forward kinematics so xpos (the fingertip) is valid.
        n = self.reset_noise
        start_q = self.np_random.uniform(*self.jnt_range.T)
        self.data.qpos[self.q_adr] = start_q
        mujoco.mj_kinematics(self.model, self.data)
        home_tip = self.data.geom_xpos[self.tip_geom].copy()
        self.data.qpos[self.q_adr] += self.np_random.uniform(-n, n, size=2)
        self.data.qvel[self.v_adr] = self.np_random.uniform(-n, n, size=2)
        mujoco.mj_forward(self.model, self.data)


        #?Sample this episode's push: one of the 5 directions, a magnitude in
        #?[MIN_PUSH, MAX_PUSH] N, and a duration in PUSH_TIME converted to whole env steps.
        th = self.np_random.choice(PUSH_ANGLES)
        force = self.np_random.uniform(MIN_PUSH, MAX_PUSH) * np.array([-np.sin(th), 0.0, np.cos(th)])
        push_steps = round(self.np_random.uniform(*PUSH_TIME) / self.dt)


        #?start_q is stored noise-free: it is both the recovery target (home) and the
        #?reference the stage machine and progress reward compare against.
        self.ep = _Episode(start_q, force, push_steps, home_tip)
        return self._get_obs(), {"stage": STARTING}
