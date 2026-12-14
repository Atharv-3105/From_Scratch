import os 
import signal 
import sys 
import time 
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse 


PORT = int(os.environ.get("PORT", "8080"))
#We are emulating the COLD START
STARTUP_DELAY_S = float(os.environ.get("STARTUP_DELAY_S", "2"))
DEFAULT_WORK_MS = 100
MAX_WORK_MS = 60_000

def work_ms(query):
    """ 
        Function to get how long one request works
    """
    #parse_qs function converts the query into dict--> parse_qs("ms=250") ==> {"ms": ["250"]}
    values = parse_qs(query).get("ms", [str(DEFAULT_WORK_MS)])
    try:
        ms = int(values[0])
    except ValueError:
        return None 
    
    return min(max(ms, 0), MAX_WORK_MS)


def make_handler(started_at, startup_delay):
    """ 
        Function which is the request handler, with the POD's start time built in
    """
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/healthz":
                #Kuberenets asks this every second; And NO TRAFFIC is sent to the POD until the /healthz return (200)
                ready = time.monotonic() - started_at >= startup_delay 
                self.reply(200 if ready else 503, "ok" if ready else "starting")
            elif url.path == "/work":
                ms = work_ms(url.query)
                if ms is None:
                    self.reply(400, "ms must be a whole number")
                    return 
                #We do sleep to prevent CPU resourcing being wasted
                time.sleep(ms / 1000)  
                self.reply(200, f"worked {ms} ms on {os.environ.get("HOSTNAME", "local")}")
            else:
                self.reply(404, "not found")
                
        def reply(self, code, text):
            body = text.encode()
            self.send_response(code)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        
        def log_message(self, *args):
            #Silence: one log line per request would flood kubectl logs
            pass 
        
    return Handler 


def make_server(port = PORT, startup_delay = STARTUP_DELAY_S):
    #HTTPServer handles 1 request at a time: 1 POD = 1 INSTANCE, as in the simulator
    return HTTPServer(("0.0.0.0", port), make_handler(time.monotonic(), startup_delay))

if __name__ == "__main__":
    #When In a CONTAINER, this program will be a process 1 and LINUX ignores SIGTERM for process
    #1 unless it has a handler
    signal.signal(signal.SIGTERM, lambda *args: sys.exit(0))
    make_server().serve_forever()
    
    
                