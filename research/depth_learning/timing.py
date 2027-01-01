"""Optional warmed CPU latency. Includes state recording and all prefix readouts."""
import argparse
import os
from pathlib import Path
import time
import numpy as np
from .model import forward, corpus, PREP, LIB
from .collect import write


def profile(path, src):
    if not LIB or os.getenv("OPENBLAS_NUM_THREADS")!='1':
        raise RuntimeError('compile kernels.so and set OPENBLAS_NUM_THREADS=1')
    *_, test = corpus(path)
    w = np.load(src/'387-1-mix.npy')
    rng = np.random.default_rng(905)
    for batch in (1,128):
        times = {d:[] for d in PREP}
        for i in range(23):
            x = test[i*batch:(i+1)*batch,:8]
            for j in rng.permutation(4):
                start = time.perf_counter_ns()
                forward(w,x,int(j)+1)
                elapsed = (time.perf_counter_ns()-start)*1e-6
                if i>=3:
                    times[PREP[j]].append(elapsed)
        for d in PREP:
            low,med,high = np.percentile(times[d],[10,50,90])
            yield dict(batch=batch,prep=d,steps=23+d,mac_per_window=387**2*(23+d),
                       repeats=20,batch_ms_p10=low,batch_ms_p50=med,batch_ms_p90=high)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('csv',type=Path)
    parser.add_argument('path')
    parser.add_argument('src',type=Path)
    args = parser.parse_args()
    write(args.csv,list(profile(args.path,args.src)))
