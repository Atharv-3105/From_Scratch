from dataclasses import dataclass , field 
from typing import Optional, Protocol 
import numpy as np 


@dataclass 
class Decision:
    """
        This is what the AutoScaler wants for the NEXT minute:
        pool: How many warm instances are present
        reasons: why the pool was changed(empty = nothing changed what the policy wanted)
        z: the 36 normalized features the agent saw; None for rules like HPA, which have no features
        The SafetyWrapper reads it to Notice inputs unlike anything seen in training
    """
    
    pool: int 
    reasons: list = field(default_factory = list)
    z: Optional[np.ndarray] = None 
    
    
    
class Autoscaler(Protocol):
    """
        Anything that scales ONE function. The agent, the fallback rule and the SafetyWrapper all have these two methods,
        so the wrapper can hold any of them, and the controller cannot tell them apart.

        Order every minute, the same as VecWarmPoolEnv:
            decision = scaler.decide(pool)     # choose the pool BEFORE the demand is known 
            ----the minute runs ...
            scaler.observe(demand)             # then learn what the demand was
    """

    def observe(self, demand: int) -> None:
        """ The minute that just ended had this demand """
        ...

    def decide(self, pool: int) -> Decision:
        """ The pool is `pool` now: what should it be for the next minute? """
        ...