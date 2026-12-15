import argparse

from pathlib import Path

#? Stable-Baselines3 responsible for the PPO and training
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize


from leg import LegSuspension
from run_log import LogCallback, run_name

#? the discount factor, this is shared by both PPO and VecNormalize return normalisation
GAMMA = 0.982
#? for plotting and logging we use very TRACE_EVERY'th episode, eg each 500th episode 
TRACE_EVERY = 500


def main(total_timesteps: int, n_envs: int, out_dir: str, name: str, seed: int):

    #? every output of this run (TensorBoard, checkpoints, logs, plots, final model, VecNormalize stats)
    #? goes under out_dir/name, so separate runs never mix or overwrite each other
    out = Path(out_dir) / name
    out.mkdir(parents = True, exist_ok = True)
    run = run_name()
    
    #? env i is seeded seed + i, so different --seed values give different episode sequences
    env = make_vec_env(LegSuspension, n_envs=n_envs, seed = seed, vec_env_cls=SubprocVecEnv)
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=GAMMA)
    
    #? configuring the PPO model
    #? We are using an AMD 5600x Processor which is a 6 core  12 thread processor
    #? this dictates our number of environments, 1 for each thread
    model = PPO(
        #? fully connected (multi-layer perceptron) policy, suited to a flat vector observation
        "MlpPolicy",
        env,
        #? Adam step size, 3e-4 is the SB3 default for PPO
        learning_rate=3e-4,
        #? steps collected per env before each update
        #? rollout is n_steps * n_envs (4096 * 16 = 65_536)
        n_steps=4096,
        #? minibatch size for each gradient step, the rollout is split into 65_536 / 512 = 128 minibatches
        batch_size = 512,
        #? number of passes over the same rollout per update (SB3 default is 10),
        #? more reuses data but risks overfitting
        n_epochs=16,
        gamma = GAMMA,
        #? GAE lambda, trades bias (lower) against variance (higher) in the advantage estimate
        gae_lambda =0.95,
        #? PPO is known for clipping the updates, the clip_range is used to adjust how much the new policy can differ from old one
        #? in our case it is set to 0,2 meaning ratio is between [0.8 and 1.2]
        clip_range = 0.2,
        #? adds a bonus for keeping some exploration, entropy (SB3 default is 0.0)
        ent_coef = 0.01,
        policy_kwargs=dict(
            #? actor network pi and critic vf, each with 2 hidden layers of 512
            net_arch=dict(pi=[512,512],vf=[512,512]),
            #? action noise is set to 0.55 instead of default 1 such that early actions are less random
            log_std_init=-0.6,
        ),
        #? folder for the TensorBoard training curves
        tensorboard_log = str(out/ "tb"),
        #? Device used is CPU only
        device = "cpu",
        #? same seed as the envs, so a run can be repeated exactly; vary it for independent runs
        seed = seed,
        #? 1 prints the training stats table after each rollout
        verbose = 1,
    )
    
    #? in order to be able to evaluate the results at different points during training
    #? we save the model each 500_000 steps
    checkpoint = CheckpointCallback(
        save_freq = max(500_000//n_envs, 1),
        save_path = str(out/"checkpoints"),
        name_prefix ="leg",
        save_vecnormalize = True,
    )
    
    logging = LogCallback(out / "logging" / run, out / "plots" / run, TRACE_EVERY)

    model.learn(total_timesteps= total_timesteps, callback = CallbackList([checkpoint, logging]),
                tb_log_name = run, progress_bar = True)
    model.save(str(out / "suspension_ppo_final"))
    env.save(str(out / "vecnormalize.pkl"))
    env.close()
    
    

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--steps", type = int, default = 1_000_000)

    parser.add_argument("--envs", type = int, default = 12)

    parser.add_argument("--out", type = str, default="spec_runs")

    #? sub-folder of --out that holds everything from this run, e.g. --name 2F5D2L_3000k
    parser.add_argument("--name", type = str, default="final")

    #? seeds the envs and PPO (network init, sampling); runs with the same seed are identical.
    #? env i gets seed + i, so space independent runs at least --envs apart (e.g. 0, 100, 200)
    #? or their env episode sequences overlap
    parser.add_argument("--seed", type = int, default = 0)

    args = parser.parse_args()

    main(args.steps, args.envs, args.out, args.name, args.seed)