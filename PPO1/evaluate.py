import argparse
import time

import numpy as np
import mujoco

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from leg import LegSuspension


STAGE_NAMES = ("starting", "compressed", "recovered")

# push-arrow drawing: metres of arrow per newton, shaft width, and colour
FORCE_SCALE = 0.1
FORCE_WIDTH = 0.05

FORCE_RGBA = np.array([0.2, 1, 0.0, 1.0], dtype=np.float32)


def draw_push(viewer, point, force):
    """Show the current push as an arrow based at `point` pointing along `force`.

    The arrow is rebuilt every frame from data.xfrc_applied, so it is only
    visible while the push is active (the env zeroes the force afterwards)."""
    scn = viewer.user_scn
    scn.ngeom = 0                                  # clear last frame's arrow

    mag = float(np.linalg.norm(force))
    if mag < 1e-9:
        return

    geom = scn.geoms[0]
    mujoco.mjv_initGeom(
        geom, mujoco.mjtGeom.mjGEOM_ARROW,
        np.zeros(3), np.zeros(3), np.zeros(9), FORCE_RGBA,
    )
    mujoco.mjv_connector(
        geom, mujoco.mjtGeom.mjGEOM_ARROW, FORCE_WIDTH,
        point, point + force * FORCE_SCALE,
    )
    scn.ngeom = 1


def main(model_path: str, stats_path: str):
    venv = DummyVecEnv([lambda: LegSuspension(render_mode="human")])

    venv = VecNormalize.load(stats_path, venv)
    venv.training = False
    venv.norm_reward = False

    model = PPO.load(model_path, env=venv, device="cpu")
    env = venv.venv.envs[0].unwrapped

    obs = venv.reset()
    ep_return, ep_len = 0.0, 0
    while env._viewer is None or env._viewer.is_running():
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = venv.step(action)

        # overlay the push arrow at the fingertip, then re-sync so it shows
        if env._viewer is not None:
            draw_push(
                env._viewer,
                env.data.xpos[env.tip_id].copy(),
                env.data.xfrc_applied[env.tip_id, :3].copy(),
            )
            env._viewer.sync()

        ep_return += float(reward[0])
        ep_len += 1
        if done[0]:
            stage = STAGE_NAMES[info[0]["stage"]]
            print(f"episode: {ep_len} steps ({ep_len * env.dt:.1f} s), return {ep_return:.1f}, "
                  f"stage reached {stage}")
            ep_return, ep_len = 0.0, 0
        time.sleep(env.dt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="runs/suspension_ppo_final.zip")
    parser.add_argument("--stats", default="runs/vecnormalize.pkl")
    args = parser.parse_args()
    main(args.model, args.stats)