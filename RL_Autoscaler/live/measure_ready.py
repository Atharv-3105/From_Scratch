import argparse 
import json 
import time 
from pathlib import Path 
from kubernetes import client, config 


#(from, to) replicas: 0 -> 1 is the true COLD START, (1, 5) is a BURST
STEPS = [(0,1), (1, 5), (5, 1), (1, 0), (0, 5), (5, 0)]

def wait_for(read_ready, target, timeout = 180, poll = 0.2, clock = time.monotonic, sleep = time.sleep):
    """ 
        Function which calculates seconds until read_ready() == target is encountered
    """
    start = clock()
    while clock() - start <= timeout:
        if read_ready() == target:
            return clock() - start 
        
        sleep(poll)
        
    raise TimeoutError(f"not {target} ready pods after {timeout}s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default = "demo-fn")
    parser.add_argument("--namespace", default = "default")
    parser.add_argument("--repeats", type = int, default = 3)
    parser.add_argument("--out", default = "reports/live/ready_times.json")
    args = parser.parse_args()
    
    #this reads ./kube/config which the `kind create cluster` writes
    config.load_kube_config()
    apps = client.AppsV1Api()
    
    def read_ready():
        status = apps.read_namespaced_deployment_status(args.name, args.namespace).status 
        #NOTE: K8s returns None, not 0 when NO POD is ready
        return status.ready_replicas or 0 

    def scale(replicas):
        #The scale subresoure: changes ONLY the REPLICA COUNT
        apps.patch_namespaced_deployment_scale(args.name, args.namespace, {"spec": {"replicas": replicas}})
        
    scale(0)
    wait_for(read_ready, 0)
    results = []
    for repeat in range(args.repeats):
        for start, target in STEPS:
            scale(target)
            seconds = wait_for(read_ready, target)
            results.append({"repeat": repeat, "from": start, "to": target, "seconds": round(seconds, 2)})
            print(results[-1], flush = True)
    
    out = Path(args.out)
    out.parent.mkdir(parents = True, exist_ok = True)
    out.write_text(json.dumps(results, indent = 2))
    print("saved", out)
    
if __name__ == "__main__":
    main()
    
    
    
