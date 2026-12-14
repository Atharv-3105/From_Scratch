from dataclasses import dataclass 
import numpy as np 
import torch 

@dataclass 
class PPOConfig:
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2 
    epochs: int = 4
    minibatch_size: int = 4096
    lr: float = 3e-4
    anneal_lr: bool = True 
    vf_coef: float = 0.5
    ent_coef: float = 0.01 
    max_grad_norm: float = 0.5 
    target_kl: float = 0.03 
    seed: int = 0
    
    
def ppo_loss(model, mb, cfg):
    """ 
        The PPO loss on one minibatch
    """
    new_logp, entropy, value = model.evaluate(mb["obs"], mb["actions"])
    log_ratio = new_logp - mb["logp"]
    ratio = log_ratio.exp()
    
    #Choice between the plain and clipped objective
    plain = -mb["adv"] * ratio 
    clipped = -mb["adv"] * ratio.clamp(1 - cfg.clip, 1 + cfg.clip)
    policy_loss = torch.max(plain, clipped).mean()
    
    value_loss = 0.5 * ((value - mb["returns"]) ** 2).mean()
    entropy_mean = entropy.mean()
    loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy_mean 
    
    with torch.no_grad():
        approx_kl = ((ratio - 1) - log_ratio).mean()  #Low-variance estimate of KL(old||new)
        clip_fraction = ((ratio - 1).abs() > cfg.clip).float().mean()
        
    stats = {
        "policy_loss": policy_loss.item(),
        "value_loss": value_loss.item(),
        "entropy": entropy_mean.item(),
        "approx_kl": approx_kl.item(),
        "clip_fraction": clip_fraction.item(),
    }
    
    return loss, stats 

def explained_variance(predicted, target):
    """ 
        Function where 1 = the critic explains everything, 0 = no better than a constant, negative = worse policy
    """
    variance = np.var(target)
    if variance < 1e-12:
        return float("nan")

    return float(1 - np.var(target - predicted) / variance)

def ppo_update(model, optimizer, batch, cfg, generator, lr = None):
    """ 
        Function to write the PPO Update logic over several passes on one batch 
    """
    if lr is not None:
        for group in optimizer.param_groups:
            group["lr"] = lr 
            
    size = len(batch["actions"])
    adv = batch["adv"]
    
    batch = {**batch, "adv": (adv - adv.mean()) / (adv.std() + 1e-8)}
    
    collected, epochs_run = [], 0
    for _ in range(cfg.epochs):
        order = torch.randperm(size, generator = generator)
        epoch_kl = []
        for start in range(0, size, cfg.minibatch_size):
            index = order[start : start + cfg.minibatch_size]
            mb = {name: tensor[index] for name, tensor in batch.items()}
            
            loss, stats = ppo_loss(model, mb, cfg)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            
            collected.append(stats)
            epoch_kl.append(stats["approx_kl"])
        
        epochs_run += 1 
        if cfg.target_kl is not None and np.mean(epoch_kl) > cfg.target_kl:
            break 
        
    
    result = {name: float(np.mean([s[name] for s in collected])) for name in collected[0]}
    result["epochs_run"] = epochs_run 
    result["explained_variance"] = explained_variance(batch["values"].numpy(), batch["returns"].numpy())
    return result 
    