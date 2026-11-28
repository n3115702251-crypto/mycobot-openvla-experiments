import pathlib,subprocess,os,hashlib,shutil
root=pathlib.Path('/root/autodl-tmp/vla-project')
installers=root/'materials/installers'
vnc=installers/'turbovnc_3.3.1_amd64.deb'
client=installers/'isaacsim-webrtc-streaming-client-2.0.0-linux-x86_64.deb'
def check(path,kind,want):
    with path.open('rb') as f:actual=hashlib.file_digest(f,kind).hexdigest()
    if actual!=want:raise RuntimeError(f'{path.name} checksum mismatch')
if not vnc.is_file():
    part=vnc.with_name(vnc.name+'.retry.part')
    output=subprocess.check_output(['bash','-c','source /etc/network_turbo >/dev/null && env -0'])
    env=os.environ.copy()
    for line in output.decode().split(chr(0)):
        key,_,value=line.partition('=')
        if key in ['http_proxy','https_proxy','no_proxy','SSL_CERT_FILE']:env[key]=value
    env.pop('ALL_PROXY',None);env.pop('HTTPS_PROXY',None);env.pop('HTTP_PROXY',None)
    subprocess.run(['curl','--http1.1','-fLsS','--connect-timeout','12','--max-time','240','--retry','2','--retry-delay','10','-o',str(part),'https://github.com/TurboVNC/turbovnc/releases/download/3.3.1/turbovnc_3.3.1_amd64.deb'],env=env,check=True)
    check(part,'sha256','5d99050312360a07c28aca484b944816aa32e9fe07912e3ed50e6bfda45f80ad')
    part.replace(vnc)
check(vnc,'sha256','5d99050312360a07c28aca484b944816aa32e9fe07912e3ed50e6bfda45f80ad')
check(client,'md5','07bd252432fb92b93bdb33b337455827')
print('DESKTOP_PACKAGES_VERIFIED',flush=True)
sources=root/'configs/remote-ui-jammy.list'
sources.write_text('deb https://archive.ubuntu.com/ubuntu jammy main universe\ndeb https://archive.ubuntu.com/ubuntu jammy-updates main universe\ndeb https://security.ubuntu.com/ubuntu jammy-security main universe\n')
apt=['apt-get','-o','Dir::Etc::sourcelist='+str(sources),'-o','Dir::Etc::sourceparts=-','-o','Acquire::Retries=1','-o','Acquire::https::Timeout=20']
env=os.environ.copy()
env['DEBIAN_FRONTEND']='noninteractive'
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy']:env.pop(k,None)
subprocess.run([*apt,'update'],env=env,check=True,timeout=300)
packages=['--no-install-recommends','--no-upgrade','--no-remove','openbox','xterm','xauth','x11-utils',str(vnc),str(client)]
plan=subprocess.check_output([*apt,'-s','install',*packages],env=env,text=True)
for l in plan.splitlines():
    if l.startswith('Remv ') or (l.startswith('Inst ') and l.split()[1].lower().startswith(('nvidia-driver','cuda-','linux-image'))):
        raise RuntimeError('System driver or removal in apt plan: '+l)
print(plan,flush=True)
subprocess.run([*apt,'-y','install',*packages],env=env,check=True,timeout=600)
print('DESKTOP_COMPONENTS_INSTALLED',flush=True)
