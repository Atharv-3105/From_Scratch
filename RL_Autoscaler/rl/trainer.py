import numpy as np 
import torch 
from rl.ppo import ppo_update 
from rl.rollout import collect_rollout 

def make_optimizer(model, cfg):
    return torch.optim.Adam(model.parameters(), lr = cfg.lr, eps = 1e-5)

def warm_up_norm(env, norm, steps, seed = 0):
    """ 
        Random play for a while so the normalizer has sensible stats before the first
        real rollout occurs
    """
    
    rng = np.random.default_rng(seed)
    obs = env.reset()
    collected = []
    for _ in range(steps):
        collected.append(obs)
        obs, _, done, _ = env.step(rng.integers(0, env.n_actions, size = obs.shape[0]))
        if done:
            obs = env.reset()
            
    norm.update(np.concatenate(collected))
    

@torch.no_grad()
def evaluate(env,model, norm):
    """ 
        Greedy Play of One Full set of EPisodes, Returns the total reward fo every epsiode, shape(N,)
    """
    obs = env.reset()
    total = np.zeros(obs.shape[0])
    for _ in range(env.length):
        action, _, _ = model.act(torch.as_tensor(norm(obs), dtype = torch.float32), greedy = True)
        obs, reward, done, _ = env.step(action.numpy())
        total += reward
        
    return total 

def train(env, model, norm, cfg, iterations, steps, optimizer = None, start_iteration = 0, log = None, on_iteration = None, run = None):
    """ 
        The PPO Loop: Collect experience --> estimate advantages --> several update passes --> update the normalizer
    """
    torch.manual_seed(cfg.seed + start_iteration)
    generator = torch.Generator().manual_seed(cfg.seed + start_iteration)
    optimizer = optimizer or make_optimizer(model, cfg)
    
    obs = env.reset()
    history = []
    for  k in range(iterations):
        iteration = start_iteration + k
        lr = cfg.lr * (1 - k / iterations) if cfg.anneal_lr else cfg.lr 
        
        batch, obs, raw = collect_rollout(env, model, norm, obs, steps, cfg.gamma, cfg.lam)
        reward_per_step = batch.pop("reward_per_step")
        stats = ppo_update(model, optimizer, batch, cfg, generator, lr = lr)
        norm.update(raw)
        
        stats.update({"iteration": iteration, "reward_per_step": reward_per_step, "lr": lr})
        history.append(stats)
        if run:
            run.log({f"train/{key}": value for key, value in stats.items() if key != "iteration"}, step = iteration)
        if log:
            log(stats)
        if on_iteration:
            on_iteration(iteration, model, optimizer, norm)
            
    return history 
    