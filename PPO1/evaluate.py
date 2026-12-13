import argparse
import time
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from leg import LegSuspension
from run_log import EpisodeLog, plot_run, run_name


STAGE_NAMES = ("starting", "compressed", "recovered")


def main(out_dir: str, name: str, model_path: str | None, stats_path: str | None, n_episodes: int):
    #? same layout as train.py: the run folder out_dir/name holds the model, its VecNormalize stats
    #? and the eval logs and plots; --model / --stats override the files (e.g. for older flat runs)
    out = Path(out_dir) / name
    model_path = model_path or str(out / "suspension_ppo_final.zip")
    stats_path = stats_path or str(out / "vecnormalize.pkl")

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
    #? stops after n_episodes finished episodes, or earlier if the viewer window is closed
    while len(log.episodes) < n_episodes and (env._viewer is None or env._viewer.is_running()):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, info = venv.step(action)

        for row in log.add(info, done):
            print(f"episode {row['episode']}: {row['length']} steps ({row['length'] * env.dt:.1f} s), "
                  f"return {row['return']:.1f}, stage reached {STAGE_NAMES[row['stage']]}")
        time.sleep(env.dt)
    venv.close()

    if log.episodes:
        run = f"{run_name()}_eval"
        log_dir, plot_dir = out / "logging" / run, out / "plots" / run
        log.save(log_dir)
        plot_run(log_dir, plot_dir)
        print(f"saved {log_dir} and {plot_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type = str, default="spec_runs")
    #? the run folder inside --out, the same --name that was given to train.py
    parser.add_argument("--name", type = str, default="final")
    #? optional overrides, default to out/name/suspension_ppo_final.zip and out/name/vecnormalize.pkl
    parser.add_argument("--model", type = str, default=None)
    parser.add_argument("--stats", type = str, default=None)
    #? number of evaluation episodes before the run stops and the logs are saved
    parser.add_argument("--episodes", type = int, default=500)
    args = parser.parse_args()
    main(args.out, args.name, args.model, args.stats, args.episodes)
 