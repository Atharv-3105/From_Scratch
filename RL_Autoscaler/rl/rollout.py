import numpy as np 
import torch 
from rl.gae import compute_gae 

def collect_rollout(env, model, norm, obs, steps, gamma, lam):
    """ 
        Play `steps` steps in all the Environments at once the normalizer is only READ so the
        stored observations are exactly what the policy saw. 'obs' is the current raw observation(N, D)
        Env Protocol: 
            env.reset() --Gives--> obs(N, D)
            env.step(actions) --Gives--> obs, reward(N,), done(bool, all episodes end together), info.
        
        When done, the rollout resets the env itself
        
        RETURNS: (flat batch of tensors, next raw obs, raw observations(steps * N, D) for the normalizer update)
    """
    
    n, dim = obs.shape 
    raw = np.zeros((steps, n, dim), dtype = np.float32)
    seen = np.zeros((steps, n, dim), dtype = np.float32)
    actions = np.zeros((steps, n), dtype = np.int64)
    logps = np.zeros((steps, n))
    values = np.zeros((steps, n))
    rewards = np.zeros((steps, n))
    dones = np.zeros((steps, n))
    
    for t in range(steps):
        raw[t] = obs 
        seen[t] = norm(obs)
        action, logp, value = model.act(torch.as_tensor(seen[t]))
        actions[t], logps[t], values[t] = action.numpy(), logp.numpy(), value.numpy()
        
        obs, rewards[t], done, _ = env.step(actions[t])
        dones[t] = float(done)
        if done:
            obs = env.reset()   #New episodes
            
    with torch.no_grad():
        last_value = model.value(torch.as_tensor(norm(obs), dtype = torch.float32)).numpy()
    
    advantages, returns = compute_gae(rewards, values, dones, last_value, gamma, lam)
    
    def flat(array, dtype):
        return torch.as_tensor(array.reshape(steps * n, *array.shape[2:]), dtype = dtype)
    
    batch = {"obs": flat(seen, torch.float32), "actions": flat(actions, torch.int64),
             "logp": flat(logps, torch.float32), "values": flat(values, torch.float32), 
             "adv": flat(advantages, torch.float32), "returns": flat(returns, torch.float32)}
    
    batch["reward_per_step"] = float(rewards.mean())
    return batch, obs, raw.reshape(steps * n, dim)