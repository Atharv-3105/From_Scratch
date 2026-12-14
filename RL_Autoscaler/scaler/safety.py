from dataclasses import dataclass 
from pathlib import Path 
import numpy as np 
from scaler.interface import Decision


class ReactiveScaler:
    """ 
        The fallback-Scaler, It follows a HPA-Style rule for Scaling.
    """
    def __init__(self, target_pct = 70, min_pool = 1):
        self.target_pct = target_pct 
        self.min_pool = min_pool 
        self.last_demand = 0
        
    def observe(self, demand):
        self.last_demand = int(demand)
        
    def decide(self, pool):
        wanted = -(-self.last_demand * 100 // self.target_pct)
        return Decision(max(wanted, self.min_pool))
    

@dataclass 
class Limits:
    """ 
        These are the Safety settings for 1-HOT function
    """
    max_pool: int   #bounds: never more than this
    min_pool: int = 0   #bounds: never fewer than this
    up_factor: int = 2  #rate limit up: at most pool x 2....
    up_step: int = 4    #.... or pool + 4, whichever is larger
    down_pct: int = 25     #rate limit down: loose at most 25% of the pool per minute
    cooldown: int = 5      #no scale-down within 5 mintues after a scale-up
    z_limit: float = 6.0    #a feature is odd if it is more than 6 standard deviations from training
    max_strange: int = 3    #a minute is strange if MORE THAN 3 features are odd
    strange_minutes: int = 3  #3 minutes in a row -> fallback;

class SafetyWrapper:
    """ 
        Wraps any autoscaler(the agent) and a fallback rule.
        Every minute: 
        1- ask both the policies (PPO, Fallback) what they want
        2- choose who decides: kill switch or strange inputs -> the fallback, otherwise the agent
        3- clamp: rate limit, then cooldown then bounds(bounds last, so they always hold)
        Every change gets a reason string
    """
    def __init__(self, inner, fallback, limits, kill_file = None):
        self.inner = inner 
        self.fallback = fallback 
        self.limits = limits 
        self.kill_file = kill_file 
        self.minute = 0
        self.last_up = None 
        self.strange_streak = 0
        self.normal_streak = 0
        self.ood = False 
        
        
    def observe(self, demand):
        #both hear every minute, so the fallback is up to date the moment it is needed
        self.inner.observe(demand)
        self.fallback.observe(demand)
        self.minute += 1
        
    
    def update_ood(self, z):
        """
            Function to Count strange and normal minutes in a row, and switch when one streak is long enough
        """
        if z is None:
            return 
        
        odd_features = (np.abs(z) > self.limits.z_limit).sum()
        strange = odd_features > self.limits.max_strange 
        #Condition to check whether this minute is strange or normal
        if strange:
            self.strange_streak += 1
            self.normal_streak = 0
        else:
            self.normal_streak += 1
            self.strange_streak = 0
        
        if self.strange_streak >= self.limits.strange_minutes:
            self.ood = True 
        if self.normal_streak >= self.limits.strange_minutes:
            self.ood = False 
            
        
    def kill_switch_on(self):
        #This is a file, not an env var 
        return self.kill_file is not None and Path(self.kill_file).exists()
    
    def rate_limit(self, pool, wanted, reasons):
        """ 
            Function to enforce rate-limits on FUNCTION minutes,
            Ex: pool of 10: allowed 7....20
            If the function wants 100 then 20 is given
            If wanting 0 gives 7
        """
        highest = max(pool * self.limits.up_factor, pool + self.limits.up_step)
        lowest = pool * (100 - self.limits.down_pct) // 100
        limited = min(max(wanted, lowest), highest)
        if limited != wanted:
            reasons.append(f"rate limit: {wanted}-->{limited}")
            
        return limited 
    
    def cooldown(self, pool, wanted, reasons):
        """ 
            Function to perform cooldown of the pool after scaling-up to prevent continuous scale-ups, 
            IF cooldown 5, scale-up at minute 10: scale-down is refused at minutes 11-14, allowed from minute 15
        """
        going_down = wanted < pool 
        recently_up = self.last_up is not None and self.minute - self.last_up < self.limits.cooldown 
        if going_down and recently_up:
            reasons.append(f"cooldown: {wanted} --> {pool}")
            return pool 
        
        return wanted 
    
    
    def bounds(self, wanted, reasons):
        bounded = min(max(wanted, self.limits.min_pool), self.limits.max_pool)
        if bounded != wanted:
            reasons.append(f"bounds: {wanted} --> {bounded}")
            
        return bounded 
    
    
    def decide(self, pool):
        """ 
            Function which decide's which policy is to be take at this minute
        """
        wish = self.inner.decide(pool)
        backup = self.fallback.decide(pool)  #Is computed every minute, but used only when needed
        self.update_ood(wish.z)
        reasons = []
        
        #WHO DECIDES
        if self.kill_switch_on():
            wanted = backup.pool
            reasons.append(f"kill switch: fallback wants {wanted}")
        
        elif self.ood:
            wanted = backup.pool 
            reasons.append(f"out of distribution: fallback wants {wanted}")
            
        else:
            wanted = wish.pool 
            
        wanted = self.rate_limit(pool, wanted, reasons)
        wanted = self.cooldown(pool, wanted, reasons)
        wanted = int(self.bounds(wanted, reasons))
        
        if wanted > pool:
            self.last_up = self.minute 
            
        return Decision(wanted, reasons, wish.z)
        