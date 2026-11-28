from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace
import json, torch, numpy as np
import train
from prefetch import BatchPreparation, plan_batches, prepare_example
torch.set_num_threads(1)
r=Path(__file__).resolve().parent
cfg=json.loads((r/'run.json').read_text())
path=Path(cfg['data'])
rows,_=train.read_episodes(SimpleNamespace(dataset=path,history_version=train.TRAVEL_VERSION),json.loads(path.read_text()),train.PLACE_WEIGHTS)
groups=train.shape_pools(rows,train.PLACE_WEIGHTS)
rng=np.random.default_rng(1623)
sampler=train.Sampler(groups,rng)
stages,probabilities=zip(*train.PLACE_WEIGHTS.items())
jobs=[plan_batches(stages,probabilities,28,sampler,rng,True) for _ in range(8)]
stats=json.loads(path.read_text())['action_statistics']
proc=train.load_processor()
work=partial(prepare_example,processor=proc,stats=stats,make_example=train.make_example,augment_lateral_dwell=train.augment_lateral_dwell)
def run(workers):
    result=[]
    timings=[]
    with BatchPreparation(workers,work) as p:
        for js in jobs:
            tick=perf_counter()
            p.submit(js)
            result.append(p.take())
            timings.append(perf_counter()-tick)
    print('cpu only',workers,'workers',round(median(timings[1:]),3),'seconds/batch',flush=True)
    return result
reference=run(0)
for workers in (4,6):
    out=run(workers)
    for a,b in zip(reference,out,strict=True):
        for x,y in zip(a,b,strict=True):
            assert all(torch.equal(x[k], y[k]) for k in x)
    print('verified exactly equal',workers,flush=True)
