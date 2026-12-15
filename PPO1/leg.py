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

#PUSH_ANGLES = np.deg2rad(np.linspace(-90.0,90.0,360))
PUSH_ANGLES = np.deg2rad([-90,90])
MIN_PUSH = 0.5                 #?N, lower bound of the random push magnitude
MAX_PUSH = 1.5                 #?N, upper bound of the random push magnitude
#? s, random push duration range; from 0.5 s every push has an impulse >= 0.25 N*s,
#? below which a fully compliant leg could not reach any band
PUSH_TIME = (0.5, 2.0)
POSE_TOL = 0.1                 #?rad, per-joint tolerance for "recovered to home"
STOP_SPEED = 0.1              #?rad/s, below this a joint counts as stopped
#?J, motor energy needed after the push for a return to count; 0.1 J at gear 6,
#?scaled by the motor torque ratio 0.85 / 6
MIN_RETURN_ENERGY = 0.014
STARTING, COMPRESSED, RECOVERED = range(3)

#?names of the observation entries, in _get_obs order; info["obs"] uses them as keys
OBS_NAMES = (
    "hip_angle", "knee_angle", "hip_velocity", "knee_velocity", "tip_x", "tip_z",
    "hip_start", "knee_start", "motor_energy", "push_energy", "pushing",
    "time_since_start", "time_since_push", "energy_since_push",
    "target", "half_width", "sigma",
)

#?displacement = fingertip movement along the push direction, positive when it yields.
#?Each episode draws one band (fractions of MODEL_HEIGHT) and one kernel width; the
#?reward is 1 on a plateau of midpoint +/- PLATEAU x band width, then tapers with a
#?Gaussian of width sigma = fraction x taper distance, and is 0 outside the band.
#?20-25 % lies inside 20-30 % on purpose: same region, tighter tolerance.
MODEL_HEIGHT = 0.22            #?m
BANDS = MODEL_HEIGHT * np.array([(0.15, 0.20), (0.20, 0.25), (0.20, 0.30), (0.30, 0.40), (0.40, 0.45)])
PLATEAU = 0.10
SIGMA_FRACS = np.linspace(0.35, 0.70, 10)  #?band-edge reward from 0.03 % to 13 % of the peak
OVERSHOOT_SCALE = 0.015        #?m, growth length of the exponential penalty above the band
HEIGHT_PENALTY = 15.0          #?paid once when the fingertip passes max_height
TIMEOUT_PENALTY = 0.2          #?paid once when the episode times out or the leg gets stuck

#?push arrow: length is proportional to force (0.5-1.5 N -> 0.05-0.15 m), head on the
#?fingertip surface; colour runs through these stops, evenly spaced from MIN_PUSH to MAX_PUSH
ARROW_SCALE = 0.1             #?m of arrow per N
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
    start_q: np.ndarray        #? home pose = the joint angles this episode starts in
    force: np.ndarray          #? world-frame push vector applied to the fingertip
    push_steps: int            #? number of env steps the push lasts
    home_tip: np.ndarray       #? fingertip position at the home pose (ghost + displacement ref)
    band: np.ndarray           #? m, (low, high) displacement band drawn for this episode
    sigma: float               #? m, Gaussian taper width drawn for this episode
    prev_action: np.ndarray = field(default_factory=lambda: np.zeros(2))
    motor_energy: float = 0.0  #? Joules, sum of |joint torque * angle change| so far
    push_energy: float = 0.0   #? Joules, measures the energy exerted by the push on the fingertip
    return_energy: float = 0.0 #? Joules, motor energy spent since the push ended
    excess: float = 0.0        #? Joules, motor energy beyond the push energy (floored at 0)
    t: int = 0                 #? env steps taken this episode
    still: int = 0             #? consecutive post-push steps stuck away from home
    stage: int = STARTING
    done: bool = False         #? episode has terminated or truncated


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
        max_height: float = 0.6 * MODEL_HEIGHT,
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
        ###?*max height: how far the fingertip may be displaced along the push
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
            r_displacement=0.85,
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
        #?  [14] target displacement (band midpoint)  [15] band half-width  [16] sigma   (m)
        #?       the goal the reward asks for, so one policy can serve every band (UVFA)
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
                ep.band.mean(), np.ptp(ep.band) / 2, ep.sigma,
            ],
        ]).astype(np.float32)

    def step(self, action):
        ep = self.ep

        pushing = ep.t < ep.push_steps                                      #? pushing state boolean based on if simulation steps surpassed total push steps
        q_prev = self.data.qpos[self.q_adr].copy()                          #? store previous position information
        com_prev = self.data.xipos[self.tip_id].copy()                      #? store previous position of the COM (center of mass) of fingertip
        self.data.ctrl[:] = action                                          #? we apply the action 
        self.data.xfrc_applied[self.tip_id, :3] = ep.force * pushing        #? calculate the force applied to the fingertip
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)        #? perform the simulation step
        mujoco.mj_kinematics(self.model, self.data)                         #? update model pose
        ep.t += 1                                                           #? advance time steps


        #?Read back the state and derive the flags the rest of step() needs.
        q, dq = self.data.qpos[self.q_adr], self.data.qvel[self.v_adr]
        push_dir = ep.force / np.linalg.norm(ep.force)                      #? unit vector of the push
        disp = (self.data.xpos[self.tip_id] - ep.home_tip) @ push_dir       #? fingertip displacement along the push, positive when it yields
        dev = np.abs(q - ep.start_q)                                        #? deviation from starting position for each joint
        after = ep.t >= ep.push_steps                                       #? True once the push has finished
        home = np.all(dev <= POSE_TOL)                                      #? Check if both joints are back to initial position (within tolerance POSE_TOL 0.2 rad)
        
        #? This section calculates the energy used over this step.
        #* formula used is : torque * change of angle and force * displacement
        #? this is possible because the motor torque and push force are constant over a timestep
        #? the push is applied at the center of mass , xipos, and as such that is the point used to measure displacement
        #? drive is the total work or effort the motors have performed since the last step
        #?(qfrc_bias = gravity and Coriolis): positive means the motors moved the leg themselves.
        
        torque = self.data.qfrc_actuator[self.v_adr]                                                            #? get torque
        step_energy = np.sum(np.abs(torque * (q - q_prev)))                                                     #? calculate energy used in this step
                                                                                                                
                                                                                                                #? UPDATES
        ep.motor_energy += step_energy                                                                          #? total motor energy for episode
        ep.return_energy += (not pushing) * step_energy                                                         #? energy used to return to initial position
        ep.push_energy += self.data.xfrc_applied[self.tip_id, :3] @ (self.data.xipos[self.tip_id] - com_prev)   #? total push energy applied
        drive = (torque - self.data.qfrc_bias[self.v_adr]) @ (q - q_prev)                                       


        #?Stuck timer and the 3-stage machine. `still` counts consecutive post-push
        #?steps that are stationary AND away from home; it resets to 0 the instant
        #?any of those conditions fails (the boolean multiply does the reset).
        #?Reaching home only counts as RECOVERED if the motors brought the leg back:
        #?they must have spent MIN_RETURN_ENERGY since the push ended, so a leg
        #?that falls home under gravity alone (zero action) does not count.
        
        #? In order to know whether the robot is moving or not we compute a 3 stage machine 
        #? this counts consecutive steps that are stationary while also not in home state
        #? it resets to 0 when one of the conditions fail, for example when the joints move more that STOP_SPEED )
        #* in order to count as RECOVERED the following must be true:
        #* energy spent reaching home is above MIN_RETURN_ENERGY, counting from end of push
        #? this was created in order to not reward a leg that simply falls from gravity 
        ep.still = (ep.still + 1) * (after and not home and np.all(np.abs(dq) < STOP_SPEED))
        if ep.stage == STARTING and after and not home:
            ep.stage = COMPRESSED
        elif ep.stage == COMPRESSED and home and ep.return_energy >= MIN_RETURN_ENERGY:
            ep.stage = RECOVERED


        #?End conditions. Recovering ends the episode (as reaching the target does
        #?in Wiberg et al. 2023). Failures: the fingertip is displaced more than max_height
        #?along the push (HEIGHT_PENALTY), or the leg is stuck for max_response_time
        #?(5 s = 500 steps) or runs out of time (TIMEOUT_PENALTY).
        #? END CONDITION 
        #* Recovery ends episode (as depicted in Wiberg et al. 2023)
        #! FAILURE
        #! fingertip displaced along the push beyond max_height (relative to starting position)
        #! leg surpasses max_response_time  (5 s in the previously defined still position)
        #! simulation runs out of time and TIMEOUT_PENALTY is applied
        too_high = disp > self.max_height                               #? too compliant, does not fight back on push
        stuck = ep.still >= self.max_response_time / self.dt            #? does not move for too long
        terminated = bool(ep.stage == RECOVERED or too_high or stuck)   #? terminate if recovered, too compliant or too slow to move
        truncated = ep.t >= self.max_episode_steps                      #? if the current steps are under the max steps allowed 
        ep.done = terminated or truncated
        if too_high:
            failure = HEIGHT_PENALTY                                    #? update penalty based on reason
        elif ep.done and ep.stage != RECOVERED:
            failure = TIMEOUT_PENALTY                                   #? update penalty based on reason
        else:
            failure = 0.0


        #? Reward terms (penalties are already negative, so reward is a plain sum).
        yielding = drive <= 0 or np.all(np.abs(dq) < STOP_SPEED)
        
        #? in order to define a spring behaviour we have to teach it an idealised behaviour
        #? this displacement band refers to the compliance of the spring and can be tuned
        #? a close band results in a stiffer suspension
        #? a far away band results in a complaint spring
        #? a narrow band asks for a more precise response
        low, high = ep.band
        in_band = low <= disp <= high
        taper = max(0.0, abs(disp - (low + high) / 2) - PLATEAU * (high - low))  #? distance past the plateau
        d_prev = np.linalg.norm(q_prev - ep.start_q)
        d = np.linalg.norm(q - ep.start_q)
        
        #? excess energy is calculated by the difference between the energy the push applied vs the energy the motors exerted to stay within band and recover
        excess = max(0.0, ep.motor_energy - ep.push_energy)  
        terms = {
            #? max displacement reward is 1 and is only applied if:
            #? the pushing force is active and has done net positive work on the tip
            #? (so gravity alone cannot carry the tip into the band and be paid)
            #? the finger tip is inside of the band: 1 on the plateau, Gaussian taper beyond it
            #? motors are not driving (to not push itself in the band)
            "r_displacement": pushing * (ep.push_energy > 0) * in_band * yielding
            * np.exp(-(taper / ep.sigma) ** 2),
            
            #? Wiberg et al. (2023) based progress term which is the rate of approach to home
            #? calculated with (d_prev - d) * control frequency, in rad/s
            #? only after push ended
            #? only on steps the motor are working
            "r_progress": (not pushing) * (step_energy > 0) * (d_prev - d) / self.dt,
            
            #? Wiberg et al. (2023) based one off reward when target is reached
            #? reaching target also ends the episode
            "r_target": float(ep.stage == RECOVERED),
            
            #? defining the power efficiency desired, with the motors using the same or less energy to recover 
            #? than the push exerted to displace it
            #? final episode total is in -excess_final
            "p_proportionality": -(excess - ep.excess),
            
            #? teaching the robot not to go above the complaince band
            #? penalty is exponential,
            #? 0 at band top
            #? 1 at max height 
            "p_overshoot": -min(1.0, np.expm1(max(0.0, disp - high) / OVERSHOOT_SCALE)
                                / np.expm1((self.max_height - high) / OVERSHOOT_SCALE)),
            
            #? the squared change in action which is used to prevent jitteriness 
            "p_smoothness": -np.sum((action - ep.prev_action) ** 2),
            
            #? in order to prioritise fast recovery we apply a penalty for being alive 
            #? -0.2 x weight 0.1 = -0.02 per step (-20 over 10 s).
            "p_alive": -0.2,
            
            "p_failure": -failure,
        }

        #? give state information forward and combine weighted terms
        #? info contains raw and weighted information and the observation name for logging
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
        
        #? mj_resetData clears qpos/qvel 
        #? sets force and ctrl to defaults
        mujoco.mj_resetData(self.model, self.data)


        #?Randomise the home pose over the full joint range and record where the
        #?fingertip sits in it (noise-free), then add small noise to the live state
        #?and run forward kinematics so xpos (the fingertip) is valid.
        
        #? randomise the home pose over all joints and record fingertip position 
        #? add small noise to live state
        #? run forward kinematics such that xpos, fingertip, is valid 
        n = self.reset_noise
        start_q = self.np_random.uniform(*self.jnt_range.T)
        self.data.qpos[self.q_adr] = start_q
        mujoco.mj_kinematics(self.model, self.data)
        home_tip = self.data.geom_xpos[self.tip_geom].copy()
        self.data.qpos[self.q_adr] += self.np_random.uniform(-n, n, size=2)
        self.data.qvel[self.v_adr] = self.np_random.uniform(-n, n, size=2)
        mujoco.mj_forward(self.model, self.data)


        #?Sample this episode's push: a direction from PUSH_ANGLES, a magnitude in
        #?[MIN_PUSH, MAX_PUSH] N, and a duration in PUSH_TIME converted to whole env steps.

        #? get the push direction for this episode randomly between the list of possible choices
        #? get the push strength randomly from [MIN_PUSH, MAX_PUSH] range
        #? get the push duration randomly from PUSH_TIME range and convert to env steps
        th = self.np_random.choice(PUSH_ANGLES)
        force = self.np_random.uniform(MIN_PUSH, MAX_PUSH) * np.array([-np.sin(th), 0.0, np.cos(th)])
        push_steps = round(self.np_random.uniform(*PUSH_TIME) / self.dt)

        #? draw the displacement band and the taper width as a fraction of the taper distance
        #? (half-width minus the plateau). Evaluation can fix them with
        #? options={"band": index into BANDS, "sigma_frac": value}; both are still drawn
        #? first, so the rest of the episode matches the random one for the same seed
        options = options or {}
        band = BANDS[options.get("band", self.np_random.integers(len(BANDS)))]
        sigma_frac = options.get("sigma_frac", self.np_random.choice(SIGMA_FRACS))
        sigma = sigma_frac * np.ptp(band) * (0.5 - PLATEAU)

        #? store the start position start_q noise free for:
        #? recovery target position (home)
        #? comparison with progress reward and state
        self.ep = _Episode(start_q, force, push_steps, home_tip, band, sigma)
        return self._get_obs(), {"stage": STARTING}
