import argparse

from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize


from leg import LegSuspension
from run_log import LogCallback, run_name

# discount factor, shared by PPO and VecNormalize's return normalisation
GAMMA = 0.982
# every TRACE_EVERY-th episode is also logged and plotted step by step
TRACE_EVERY = 500

def main(total_timesteps: int, n_envs: int, out_dir: str):
    out = Path(out_dir)
    out.mkdir(exist_ok = True) 
    run = run_name()
    
    env = make_vec_env(LegSuspension, n_envs=n_envs, seed = 0, vec_env_cls=SubprocVecEnv)
    
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=GAMMA)
    
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=4096, 
        batch_size = 512,
        n_epochs=16,
        gamma = GAMMA,
        gae_lambda =0.95,
        clip_range = 0.2,
        ent_coef = 0.01,
        policy_kwargs=dict(
            net_arch=dict(pi=[512,512],vf=[512,512]),
            log_std_init=-0.6,
        ),
        tensorboard_log = str(out/ "tb"),
        device = "cpu",
        seed = 0,
        verbose = 1,
    )
    checkpoint = CheckpointCallback(
        save_freq = max(500_000//n_envs, 1),
        save_path = str(out/"checkpoints"),
        name_prefix ="leg",
        save_vecnormalize = True,
    )
    
    logging = LogCallback(out / "logging" / run, out / "plots" / run, TRACE_EVERY)

    model.learn(total_timesteps= total_timesteps, callback = CallbackList([checkpoint, logging]),
                tb_log_name = run, progress_bar = True)
    model.save(out / "suspension_ppo_final")
    env.save(str(out / "vecnormalize.pkl"))
    env.close()
    
    

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--steps", type = int, default = 1_000_000)

    parser.add_argument("--envs", type = int, default = 16)

    parser.add_argument("--out", type = str, default="runs")

    args = parser.parse_args()

    main(args.steps, args.envs, args.out)