import pathlib,subprocess,sys,datetime
root=pathlib.Path('/root/autodl-tmp/vla-project')
archive=root/'materials/installers/isaac-sim-standalone-6.0.0-linux-x86_64.zip'
stage=root/'envs/.isaac-sim-6.0.0.extracting'
dest=root/'envs/isaac-sim-6.0.0'
stage.mkdir(parents=True,exist_ok=False)
print('START',datetime.datetime.now(datetime.timezone.utc),flush=True)
subprocess.run(['/usr/bin/unzip','-q',str(archive),'-d',str(stage)],check=True)
for filename in ['isaac-sim.sh','isaac-sim.streaming.sh','python.sh']:
    if not (stage/filename).is_file():
        raise RuntimeError('Missing executable '+filename)
stage.rename(dest)
print('EXTRACTED',dest,datetime.datetime.now(datetime.timezone.utc),flush=True)
