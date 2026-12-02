import argparse
import time


from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from barkour_env import BarkourWalk


def main(model_path: str, stats_path: str):
    venv = DummyVecEnv([lambda: BarkourWalk(render_mode="human")])
    
    venv = VecNormalize.load(stats_path, venv)
    venv.training = False
    venv.norm_reward = False
    
    model = PPO.load(model_path, env = venv, device = "cpu")
    env = venv.venv.envs[0].unwrapped
    
    obs = venv.reset()
    ep_return, ep_len = 0.0, 0
    while env._viewer is None or env._viewer.is_running():
        action, _ = model.predict(obs, deterministic = True)
        obs, reward, done, info = venv.step(action)
        
        ep_return += float(reward[0])
        ep_len += 1
        if done[0]:
            print(f"episode: {ep_len} steps ({ep_len * env.dt:.1f} s), return {ep_return:.1f}, "
                  f"final speed {info[0]['forward_speed']:.2f} m/s")
            ep_return, ep_len = 0.0, 0
        time.sleep(env.dt)
        
if __name__ =="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default = "runs/barkour_ppo_final.zip")
    parser.add_argument("--stats", default = "runs/vecnormalize.pkl")
    args = parser.parse_args()
    main(args.model, args.stats)