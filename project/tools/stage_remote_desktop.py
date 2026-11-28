import concurrent.futures
import hashlib
import pathlib
import subprocess
import urllib.request
ROOT=pathlib.Path('/root/autodl-tmp/vla-project')
OUT=ROOT/'materials/installers'
PACKAGES=[
 ('turbovnc_3.3.1_amd64.deb','https://github.com/TurboVNC/turbovnc/releases/download/3.3.1/turbovnc_3.3.1_amd64.deb','sha256','5d99050312360a07c28aca484b944816aa32e9fe07912e3ed50e6bfda45f80ad'),
 ('isaacsim-webrtc-streaming-client-2.0.0-linux-x86_64.deb','https://downloads.isaacsim.nvidia.com/isaacsim-webrtc-streaming-client-2.0.0-linux-x86_64.deb','md5','07bd252432fb92b93bdb33b337455827')
]
def fetch(entry):
    name,url,algorithm,want=entry
    dst=OUT/name
    part=dst.with_name(dst.name+'.part')
    if not dst.exists():
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url,timeout=30) as response, part.open('wb') as out:
            while b:=response.read(1024*1024):
                out.write(b)
        src=part
    else:
        src=dst
    with src.open('rb') as f:
        got=hashlib.file_digest(f,algorithm).hexdigest()
    if got!=want:
        raise RuntimeError(f'{name}: checksum mismatch, got {got}')
    if src==part:part.replace(dst)
    info=subprocess.check_output(['dpkg-deb','-f',str(dst),'Package','Version','Depends','Installed-Size'],text=True)
    print('VERIFIED',name,src.stat().st_size if src.exists() else dst.stat().st_size,info,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(fetch,PACKAGES))
