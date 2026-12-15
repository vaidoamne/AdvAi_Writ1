import argparse
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from leg import RECOVERED, LegSuspension
from run_log import EpisodeLog, plot_run, run_name


STAGE_NAMES = ("starting", "compressed", "recovered")
#? headless performance envs, one per remaining CPU thread (12 threads, 1 kept for the viewer)
N_FAST = 11
PROGRESS_EVERY = 50


def _frozen(venv, stats_path):
    #? apply the training VecNormalize statistics without updating them; rewards stay unnormalised
    venv = VecNormalize.load(stats_path, venv)
    venv.training = False
    venv.norm_reward = False
    return venv


def main(out_dir: str, name: str, model_path: str | None, stats_path: str | None, n_episodes: int,
         seed: int):
    #? same layout as train.py: the run folder out_dir/name holds the model, its VecNormalize stats
    #? and the eval logs and plots; --model / --stats override the files (e.g. for older flat runs)
    out = Path(out_dir) / name
    model_path = model_path or str(out / "suspension_ppo_final.zip")
    stats_path = stats_path or str(out / "vecnormalize.pkl")

    #? N_FAST headless envs in their own processes run as fast as the CPU allows and give the
    #? performance results; one more env is drawn in the viewer at real time and is not logged,
    #? so watching never slows or biases the results. make_vec_env adds Monitor (episode
    #? return and length in info, as in training) and seeds env i with seed + i.
    fast = _frozen(make_vec_env(LegSuspension, n_envs=N_FAST, seed=seed, vec_env_cls=SubprocVecEnv),
                   stats_path)
    view = _frozen(make_vec_env(LegSuspension, n_envs=1, seed=seed + N_FAST,
                                env_kwargs={"render_mode": "human"}), stats_path)
    view_env = view.venv.envs[0].unwrapped
    model = PPO.load(model_path, device="cpu")

    #? each fast env runs a fixed share of the episodes (as SB3's evaluate_policy does), so the
    #? results are not biased towards short episodes, which finish first
    quota = np.array([(n_episodes + i) // N_FAST for i in range(N_FAST)])
    finished = np.zeros(N_FAST, dtype=int)
    log = EpisodeLog(n_envs=N_FAST, trace_every=1)

    fast_obs, view_obs = fast.reset(), view.reset()
    next_frame = time.perf_counter()
    while np.any(finished < quota):
        action, _ = model.predict(fast_obs, deterministic=True)
        fast_obs, _, done, info = fast.step(action)
        for row in log.add(info, done & (finished < quota)):
            if (row["episode"] + 1) % PROGRESS_EVERY == 0:
                print(f"performance: {row['episode'] + 1}/{n_episodes} episodes")
        finished += done

        #? the viewer env takes one step each time its real-time slot (env.dt) comes round;
        #? if a loop pass ever takes longer than env.dt it runs late rather than catching up in
        #? a burst. Closing the window stops only the visualisation.
        viewer_open = view_env._viewer is None or view_env._viewer.is_running()
        if viewer_open and time.perf_counter() >= next_frame:
            next_frame = max(next_frame + view_env.dt, time.perf_counter())
            action, _ = model.predict(view_obs, deterministic=True)
            view_obs, _, view_done, view_info = view.step(action)
            if view_done[0]:
                episode = view_info[0]["episode"]
                print(f"viewer: {episode['l']} steps ({episode['l'] * view_env.dt:.1f} s), "
                      f"return {episode['r']:.1f}, stage reached {STAGE_NAMES[view_info[0]['stage']]}")
    fast.close()
    view.close()

    returns = np.array([row["return"] for row in log.episodes])
    recovered = np.mean([row["stage"] == RECOVERED for row in log.episodes])
    print(f"{len(returns)} episodes: recovered {recovered:.1%}, "
          f"return mean {returns.mean():.1f}, median {np.median(returns):.1f}")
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
    #? number of performance episodes (split evenly over the fast envs) before the logs are saved
    parser.add_argument("--episodes", type = int, default=500)
    #? fast env i is seeded seed + i and the viewer env seed + N_FAST; the same seed and model
    #? give the same evaluation episodes, so models can be compared on identical conditions
    parser.add_argument("--seed", type = int, default = 0)
    args = parser.parse_args()
    main(args.out, args.name, args.model, args.stats, args.episodes, args.seed)
