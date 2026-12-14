import threading 
import time
import urllib.error   as uerr
import urllib.request as ureq 
import pytest 
from live.measure_ready import wait_for 
from live.worker.app import make_server, work_ms 

def test_work_ms_reads_and_clips_the_query():
    assert work_ms("ms=250") == 250
    assert work_ms("") == 100 
    assert work_ms("ms=-5") == 0
    assert work_ms("ms=999999") == 60_000  #one bad request mustn't block a POD forever
    assert work_ms("ms=abc") is None 
    
def get(port, path):
    """ 
        (status code, text) of one GET request
    """
    try:
        with ureq.urlopen(f"http://127.0.0.1:{port}{path}", timeout = 5) as response:
            return response.status, response.read().decode()
    except uerr.HTTPError as error:
        return error.code, error.read().decode()
    
@pytest.fixture 
def server():
    server = make_server(port = 0, startup_delay = 0.3)     #port 0 means the OS will pick the free port
    thread = threading.Thread(target = server.serve_forever, daemon = True)
    thread.start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()
    
def test_not_ready_during_the_emulated_startup_then_ready(server):
    assert get(server, "/healthz")[0] == 503
    time.sleep(0.4)
    assert get(server, "/healthz") == (200, "ok")
    
    
def test_work_takes_the_asked_time(server):
    start = time.monotonic()
    status, text = get(server, "/work?ms=50")
    assert status == 200 and text.startswith("worked 50 ms")
    assert time.monotonic() - start >= 0.05 
    
def test_bad_requests(server):
    assert get(server, "/work?ms=abc")[0] == 400 
    assert get(server, "/nope")[0] == 404 
    
class FakeClock:
    """ 
        This is because time moves only when process sleeps so to have instant and exact test instead of having to wait on sleep()
    """
    def __init__(self):
        self.now = 0.0 
        
    def __call__(self):
        return self.now 
    
    def sleep(self, seconds):
        self.now += seconds 
        
def test_wait_For_returns_the_seconds_until_target_is_ready():
    readings = iter([0, 0, 1, 3, 5])
    clock = FakeClock()
    seconds = wait_for(lambda: next(readings), 5, poll = 0.5, clock = clock, sleep = clock.sleep)
    assert seconds == 2.0   #This will be the fifth reading after 4 sleeps of 0.5s
    
def test_wait_for_gives_up_after_the_timeout():
    clock = FakeClock()
    with pytest.raises(TimeoutError):
        wait_for(lambda: 0, 5, timeout = 3, poll = 0.5, clock = clock, sleep = clock.sleep)


    
    
