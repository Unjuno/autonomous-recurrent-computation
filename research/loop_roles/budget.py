"""Change preparation length on frozen prep-12 models, preserving phase."""
import csv
import sys
from pathlib import Path
import numpy as np
from .study import data, grammar, evaluate, forward


def distances(w,test,hard):
    x = test[:,:8]
    result = []
    h = forward(w,x,12,keep=True)[1]
    for mask in (1,3 if hard else 2):
        other = x.copy()
        other[:,6] ^= mask
        alt = forward(w,other,12,keep=True)[1]
        result.append([np.sqrt(np.mean((h[7+t][1]-alt[7+t][1])**2)) for t in (0,6,12)])
    return np.array(result)


if __name__=='__main__':
    writer = csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['task','seed','K','prep','bits','acc','action_rms','synonym_rms'])
    for task in ('grammar','xor','text'):
        test = data(sys.argv[1])[1] if task=='text' else grammar(task=='xor')[1]
        for seed in range(6):
            for k in (1,6):
                w = np.load(Path(sys.argv[2])/f'{task}-{seed}-{k}.npy')
                dist = distances(w,test,task=='xor') if task!='text' else None
                for prep in (0,6,12,18,24):
                    rms = dist[:,prep//6] if dist is not None and prep<=12 else ['','']
                    writer.writerow([task,seed,k,prep,*evaluate(w,test[:4096],prep),*rms])
