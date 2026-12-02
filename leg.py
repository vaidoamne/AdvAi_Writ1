import gymnasium as gym
import mujoco 
import numpy as np
import mujoco.viewer

base_xml = "A:/Adv Ai in Robotics/exports/testbody/testbody.xml"

class LegSuspension(gym.Env):
    
    def __init__(
        self,
        xml_path = base_xml,
        render_mode = None,
        sim_dt: float = 5e-4,
        frame_skip: int = 20,
        max_episode_steps: int =2000,
        reset_noise: float = 0.02,
        #! task specific
        #?
        #? 
        #?  
        action_scale: float = 0.3,
        max_height: float = 0.18,
        target_response_speed: float = 0.4,
    ):
        
        super().__init__()
        self.render_mode = render_mode
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.model.opt.timesteps = sim.dt
        self.data = mujoco.MjData(self.model)
        self.frame_skip = frame_skip
        self.max_episode_steps = max_episode_steps
        self.max_height = max_height
        self.dt = sim_dt * frame_skip