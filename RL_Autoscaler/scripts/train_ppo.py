import argparse 
import json 
from dataclasses import asdict 
from pathlib import Path 
import numpy as np 
import torch 
from features.builder import function_avg_duration
from rl.checkpoint import save_checkpoint
from rl.networks import ActorCritic
from rl.normalize import RunningNorm
from rl.ppo import PPOConfig
from rl.trace_env import OBS_DIM, LearnedPolicy, TraceEnv
from rl.trainer import make_optimizer, train, warm_up_norm 
from sim.batch import function_constants
from sim.evaluate import evaluate_policy
from sim.metrics import summarize, to_per_function 
from traces.demand import subset_demand 
from traces.splits import cell_mask 
from utils.config import load_config 
from rl.checkpoint import load_checkpoint 

def validate(model, norm, rows, world):
    """ 
        Greedy score on the fixed validation function-days, through the SAME eval harness the baselines used
    """
    policy = LearnedPolicy(model, norm, world["table"], world["demand"], world["constants"], world["avg_duration"], hide_gaps = world["hide_gaps"])
    episodes = evaluate_policy(policy, world["table"], world["demand"], world["counts"], rows, world["constants"], world["sim_config"], batch_size = 256)
    return summarize(to_per_function(episodes))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", default = None)
    parser.add_argument("--rho", type = float, default = 10)
    parser.add_argument("--seed", type = int, default = 0)
    parser.add_argument("--iterations", type = int, default = 100)
    parser.add_argument("--episodes", type = int, default = 256)  
    parser.add_argument("--eval-every", type = int, default = 10)
    parser.add_argument("--lr", type = float, default = 3e-4)
    parser.add_argument("--gamma", type = float, default = 0.9)
    parser.add_argument("--ent-coef", type = float, default = 0.01)
    parser.add_argument("--hidden", type = int, default = 64)
    parser.add_argument("--data-dir", default = "data/processed")
    parser.add_argument("--out", default = None)
    parser.add_argument("--wandb", action = "store_true")
    parser.add_argument("--wandb-id", default = None)
    parser.add_argument("--sim-config", default = "configs/sim.yaml")
    parser.add_argument("--no-gaps", action = "store_true")
    args = parser.parse_args()
    
    out = Path(args.out or f"runs/rho{args.rho:g}_seed{args.seed}")
    out.mkdir(parents = True, exist_ok = True)
    
    sim_config = load_config(args.sim_config)
    sim_config["rho"] = args.rho 
    splits = load_config("configs/splits.yaml")
    table, demand = subset_demand(args.data_dir)
    counts = np.load(Path(args.data_dir) / "subset_minutes.npy", mmap_mode = "r")
    constants = function_constants(table, demand, splits["days"]["train"])
    avg_duration = function_avg_duration(table, splits["days"]["train"])
    world = {"table": table, "demand": demand, "counts": counts, "constants": constants, "avg_duration": avg_duration, "sim_config": sim_config, "hide_gaps": args.no_gaps}
    
    train_rows = np.nonzero(cell_mask(table, "train", splits).to_numpy())[0]
    val_rows = np.nonzero(cell_mask(table, "val", splits).to_numpy())[0]
    
    torch.manual_seed(args.seed)
    env = TraceEnv(table, demand, train_rows, constants, avg_duration, sim_config, n_episodes = args.episodes, seed = args.seed, hide_gaps = args.no_gaps)
    start = 0
    if args.init:
        model, _, norm, _, last_iteration = load_checkpoint(args.init)
        start = last_iteration + 1
        
    else:
        model, norm = ActorCritic(OBS_DIM, env.n_actions, hidden = args.hidden), RunningNorm(OBS_DIM)
    cfg = PPOConfig(seed = args.seed, lr = args.lr, gamma = args.gamma, ent_coef = args.ent_coef)
    optimizer = make_optimizer(model, cfg)
    if not args.init:   # a loaded norm already has its statistics
        warm_up_norm(env, norm, steps = env.length, seed = args.seed)
    run = None 
    if args.wandb:
        import wandb
        if args.wandb_id:
            run = wandb.init(project = "rl-autoscaler", id = args.wandb_id, resume = "must")
            run.config.update({f"phase2_{k}": v for k, v in vars(args).items()}, allow_val_change = True)
        else:
            run = wandb.init(project = "rl-autoscaler", name = out.name, group = f"rho{args.rho:g}", config = {**asdict(cfg), **vars(args)})
        (out / "wandb_id.txt").write_text(run.id, encoding = "utf-8")
        run.log({"phase/rho": args.rho}, step = start)   # marks where the cold-start price changed

    # All iteration numbers are absolute, so phase 2 continues after phase 1
    end = start + args.iterations - 1
    save_at = {start + int(args.iterations * share) - 1 : name for share, name in [(0.1, "ckpt_10"), (0.3, "ckpt_30")]}
    save_checkpoint(out / "ckpt_0.pt", model, optimizer, norm, cfg, iteration = -1)
    best = {"reward": -np.inf}
    curve = []
    
    def on_iteration(iteration, model, optimizer, norm):
        if iteration in save_at:
            save_checkpoint(out / f"{save_at[iteration]}.pt", model, optimizer, norm, cfg, iteration)
        
        last = iteration == end
        if iteration % args.eval_every == 0 or last:
            metrics = validate(model, norm, val_rows, world)
            curve.append({"iteration": iteration, **metrics})
            print(f"    val it {iteration}: reward/day {metrics['reward_per_day']:.4f}" f"cold% mea {metrics['cold_pct_mean']:.2f} waste {metrics['waste_gbmin_per_day']:.1f}")
            if run:
                run.log({f"val/{k}": v for k, v in metrics.items()}, step = iteration)
            if metrics["reward_per_day"] > best["reward"]:  #best checkpoint to be used on validation
                best["reward"] = metrics["reward_per_day"]
                save_checkpoint(out / "best.pt", model, optimizer, norm, cfg, iteration)
    
    def show(stats):
        if stats["iteration"] % 5 == 0:
            print(f"it {stats['iteration']:4d} r/step {stats['reward_per_step']:.4f} entropy {stats['entropy']:.3f} kl {stats['approx_kl']:.4f} clip {stats['clip_fraction']:.3f} explained-variance {stats['explained_variance']:.2f}")
            

    train(env, model, norm, cfg, args.iterations, steps = env.length, optimizer = optimizer, log = show, on_iteration = on_iteration, run = run, start_iteration = start)
    save_checkpoint(out / "ckpt_100.pt", model, optimizer, norm, cfg, iteration = end)
    (out/"val_curve.json").write_text(json.dumps(curve, indent = 2), encoding = "utf-8")
    if run:
        run.finish()
        
        
if __name__ == "__main__":
    main()
