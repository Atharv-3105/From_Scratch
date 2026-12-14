import time
import torch
import sys 
from dataclasses import asdict
import wandb
from rl.networks import ActorCritic
from rl.normalize import RunningNorm
from rl.ppo import PPOConfig
from rl.sanity_check import OBS_DIM, SanityEnv, action_rewards, load_sim_config
from rl.trainer import evaluate, train, warm_up_norm


def reference_scores(env):
    """ Per-episode averages: oracle (best action each minute), best single fixed action, uniform-random policy """
    env.reset()
    rewards = action_rewards(env)                                        # (actions, N, T)
    oracle = rewards.max(axis = 0).sum(axis = 1).mean()
    best_fixed = rewards.sum(axis = 2).mean(axis = 1).max()              # one fixed action for every episode
    random = rewards.mean(axis = 0).sum(axis = 1).mean()
    return oracle, best_fixed, random


def main(iterations = 150, n_episodes = 32, length = 240, seed = 0):
    config = load_sim_config(kappa = 0.0)
    oracle, fixed, random = reference_scores(SanityEnv(config, n_episodes, length, seed = 123))
    print(f"oracle {oracle:.3f}  best fixed action {fixed:.3f}  random {random:.3f}")

    torch.manual_seed(seed)
    env = SanityEnv(config, n_episodes, length, seed = seed)
    model, norm = ActorCritic(OBS_DIM, env.n_actions), RunningNorm(OBS_DIM)
    cfg = PPOConfig(seed = seed, minibatch_size = 512, lr = 1e-3, gamma = 0.9)
    warm_up_norm(env, norm, steps = length)

    start = time.time()
    use_wandb = "--wandb" in sys.argv 
    run = wandb.init(project = "kube-ppo-autoscaler", name = f"smoke-seed{seed}", config = asdict(cfg)) if use_wandb else None 

    def log(s):
        if s["iteration"] % 5 == 0:
            print(f"it {s['iteration']:3d} r/step {s['reward_per_step']:.4f} ent {s['entropy']:.3f} "
                  f"kl {s['approx_kl']:.4f} clip {s['clip_fraction']:.3f} ev {s['explained_variance']:.2f}")

    train(env, model, norm, cfg, iterations, steps = length, log = log, run = run)

    got = evaluate(SanityEnv(config, n_episodes, length, seed = 123), model, norm).mean()
    if run:
        run.log({"eval/return": got, "eval/gap_closed": (got - fixed) / (oracle - fixed)}, step = iterations)
        run.finish()
        


if __name__ == "__main__":
    main()