"""Validation-only learning-rate screening."""
import sys
from argparse import Namespace
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from .train import fit


if __name__ == '__main__':
    jobs = []
    for scale,beta in [(.1,7.),(.25,7.),(.05,7.),(.1,2.),(.25,2.),(.1,1.),(.25,1.)]:
        folder = Path(sys.argv[2])/f'{scale}_{beta}'
        folder.mkdir(parents=True,exist_ok=True)
        args = Namespace(path=sys.argv[1],width=387,batch=32,beta=beta,steps=384,
                         scale=scale,folder=folder,save=True,test=False)
        jobs.append((args, 'mix', 0))
    with ProcessPoolExecutor(7) as pool:
        list(pool.map(fit,jobs))
