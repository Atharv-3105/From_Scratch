from dataclasses import asdict 
import torch
from rl.networks import ActorCritic 
from rl.normalize import RunningNorm 
from rl.ppo import PPOConfig

def save_checkpoint(path, model, optimizer, norm, cfg, iteration):
    torch.save({
        "model_args": model.init_args(),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "norm": norm.state_dict(),
        "cfg": asdict(cfg),
        "iteration": iteration,
    }, path)
    


def load_checkpoint(path):
    saved = torch.load(path, weights_only = False)
    model = ActorCritic(**saved["model_args"])
    model.load_state_dict(saved["model"])
    
    norm = RunningNorm(saved["model_args"]["obs_dim"])
    norm.load_state_dict(saved["norm"])
    
    cfg = PPOConfig(**saved["cfg"])
    optimizer = torch.optim.Adam(model.parameters(), lr = cfg.lr, eps = 1e-5)
    optimizer.load_state_dict(saved["optimizer"])
    return model, optimizer, norm, cfg, saved["iteration"]

