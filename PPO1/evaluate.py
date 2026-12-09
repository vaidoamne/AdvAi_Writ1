import argparse
import time
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from leg import LegSuspension
from run_log import EpisodeLog, plot_run, run_name


STAGE_NAMES = ("starting", "compressed", "recovered")


def main(model_path: str, stats_path: str, out_dir: str):
    #?Monitor adds the episode return and length to info, as in training
    venv = DummyVecEnv([lambda: Monitor(LegSuspension(render_mode="human"))])

    venv = VecNormalize.load(stats_path, venv)
    venv.training = False
    venv.norm_reward = False

    model = PPO.load(model_path, env=venv, device="cpu")
    env = venv.venv.envs[0].unwrapped

    #?every evaluation episode is logged step by step
    log = EpisodeLog(n_envs=1, trace_every=1)
    obs = venv.reset()
    while env._viewer is None or env._viewer.is_running():
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, info = venv.step(action)

        for row in log.add(info, done):
            print(f"episode {row['episode']}: {row['length']} steps ({row['length'] * env.dt:.1f} s), "
                  f"return {row['return']:.1f}, stage reached {STAGE_NAMES[row['stage']]}")
        time.sleep(env.dt)

    if log.episodes:
        run = f"{run_name()}_eval"
        log_dir, plot_dir = Path(out_dir) / "logging" / run, Path(out_dir) / "plots" / run
        log.save(log_dir)
        plot_run(log_dir, plot_dir)
        print(f"saved {log_dir} and {plot_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="A:/Adv Ai in Robotics/AdvAiWrit1/PPO1/runs/2F5D2L_3000k_final.zip")
    parser.add_argument("--stats", default="A:/Adv Ai in Robotics/AdvAiWrit1/PPO1/runs/2F5D2L_3000k_vecnormalize.pkl")
    parser.add_argument("--out", default="runs")
    args = parser.parse_args()
    main(args.model, args.stats, args.out)
 