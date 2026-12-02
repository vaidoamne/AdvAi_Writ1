import gymnasium as gym
import mujoco 
import numpy as np
import mujoco.viewer

model = mujoco.MjModel.from_xml_path(r"A:\Adv Ai in Robotics\exports\leg\leg.xml")
data = mujoco.MjData(model)


for _ in range(1000):
    mujoco.mj_step(model, data)
    