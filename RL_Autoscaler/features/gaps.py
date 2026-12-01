import numpy as np 

MAX_GAP = 1440
GAP_FEATURE_NAMES = ["call_now", "call_next_5", "call_next_15", "log_n_gaps", "log_median_gap", "gap_cv", "busy_last_60", "busy_last_day"]

def gap_histograms(table, demand, rows):
    """ 
        get for every chosen row: how often each gap between two busy minutes happened on that function's PREVIOUS days.
        Returns: (rows, MAX_GAP + 2): column g count gaps of g minutes, the last column the longer ones
    """
    rows = np.asarray(rows)
    func_ids, days = table["func_id"].to_numpy(), table["day"].to_numpy()
    width = demand.shape[1]
    result = np.zeros((len(rows), MAX_GAP + 2), dtype = np.int64)
    
    for func_id in set(func_ids[rows]):
        own = np.flatnonzero(func_ids == func_id)
        day_of, minute_of = np.nonzero(demand[own] > 0)
        busy = np.sort((days[own][day_of] - 1) * width + minute_of)
        gaps = np.minimum(np.diff(busy), MAX_GAP + 1)
        for k in np.flatnonzero(func_ids[rows] == func_id):
            #A gap is only known when its SECOND call has happened: Keep those that ended before TODAY
            known = busy[1:] < (days[rows[k]] - 1) * width 
            result[k] = np.bincount(gaps[known], minlength = MAX_GAP + 2)
            
    
    return result 


def gap_features(histograms, demand, yesterday):
    """ 
        Function to get the features of minute t    
    """
    n, width = demand.shape 
    history = np.concatenate([yesterday, demand], axis = 1)
    now = width + np.arange(width)
    
    #Minutes since the last call(1 - the minute just before), at most MAX_GAP
    position = np.arange(2 * width)
    last = np.maximum.accumulate(np.where(history > 0, position, -1), axis = 1)[:, now - 1]
    since = np.where(last < 0, MAX_GAP, np.minimum(now - last, MAX_GAP))
    
    #up_to[g] = number of gaps shorter than g, so a difference of two entries counts a range of gaps
    up_to = np.concatenate([np.zeros((n, 1), dtype = np.int64), np.cumsum(histograms, axis = 1)], axis = 1)
    total = up_to[:, -1:]
    before = np.take_along_axis(up_to, since, axis = 1)
    still_open = total - before 
    
    def call_within(minutes):
        end = np.minimum(since + minutes, MAX_GAP + 1)
        ended = np.take_along_axis(up_to, end, axis = 1) - before 
        return ended / (still_open + 1) 
    
    #Shape of the gap distribution: one value per episode
    sizes = np.arange(MAX_GAP + 2)
    count = np.maximum(total[:, 0], 1)
    mean = (histograms * sizes).sum(axis = 1) / count 
    spread = np.sqrt(np.maximum((histograms * sizes ** 2).sum(axis = 1) / count - mean ** 2, 0))
    median = (np.cumsum(histograms, axis = 1) * 2 >= total).argmax(axis = 1)
    
    busy = np.concatenate([np.zeros((n, 1), dtype = np.int64), np.cumsum(history > 0, axis = 1)], axis = 1)
    across = lambda column: np.broadcast_to(column[:, None], (n, width))
    return np.stack([
        call_within(1), call_within(5), call_within(15), across(np.log1p(total[:, 0])), across(np.log1p(median)), across(spread / np.maximum(mean, 1)),
        (busy[:, now] - busy[:, now - 60]) / 60, (busy[:, now] - busy[:, now - width]) / width
        ], axis = 2).astype(np.float32)
    