from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image

def plan_batches(stages, probabilities, batch_size, sampler, rng, augment):
    jobs = []
    for name in rng.choice(stages,batch_size,p=probabilities):
        sample = sampler.draw(name)
        extra = int(rng.integers(5)) if augment and name in ("place", "place_lower", "release", "retreat_start", "retreat_continue") else None
        gain = offset = None
        if augment and rng.random() < .5:
            gain = rng.uniform(.98,1.02)
            offset = rng.uniform(-2,2)
        jobs.append((sample,extra,gain,offset))
    return jobs

def prepare_example(job, processor, stats, make_example, augment_lateral_dwell):
    sample, extra, gain, offset = job
    state = augment_lateral_dwell(sample.state,extra) if extra is not None else sample.state
    with Image.open(sample.image) as image:
        if gain is not None:
            lut = [max(0,min(255,round(gain*v+offset))) for v in range(256)]
            image = image.point(lut*3)
        return make_example(processor,image,sample.instruction,sample.action,stats,state)

class BatchPreparation:
    def __init__(self, workers, prepare):
        self.workers = workers
        self.prepare = prepare
        self.pool = None
        self.pending = None

    def __enter__(self):
        if self.workers:
            self.pool = ThreadPoolExecutor(max_workers=self.workers,thread_name_prefix="vla-input")
        return self

    def submit(self, jobs):
        if self.pending is not None:
            raise RuntimeError("Previous batch has not been taken")
        self.pending = [self.pool.submit(self.prepare,j) for j in jobs] if self.pool else jobs

    def take(self):
        if self.pending is None:
            raise RuntimeError("No batch is ready to take")
        pending, self.pending = self.pending, None
        return [f.result() for f in pending] if self.pool else [self.prepare(j) for j in pending]

    def __exit__(self, *_exc):
        if self.pool:
            self.pool.shutdown(wait=True,cancel_futures=True)
