
import os,sys,json,time,pathlib,hashlib,shutil,subprocess,concurrent.futures,threading,urllib.request,xml.etree.ElementTree as ET
ROOT=pathlib.Path('/root/autodl-tmp/vla-project')
LOG=ROOT/'logs/resource-download.log'
STATE=ROOT/'materials/metadata/download-status.json'
MANIFEST=ROOT/'materials/metadata/download-manifest.json'
REV='47a0ec7fc4ec123775a391911046cf33cf9ed83f'
LOCK=threading.RLock()
BUDGET=70_000_000_000
RESERVE=10_000_000_000
STATUS={}
for d in ['logs','models/openvla-7b','materials/installers','materials/docs','materials/metadata','configs']:
 (ROOT/d).mkdir(parents=True,exist_ok=True)
os.environ.update({k:'http://127.0.0.1:18081' for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy']})
os.environ['GIT_TERMINAL_PROMPT']='0'

def emit(message):
 with LOCK:
  line=time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime())+' '+message
  print(line,flush=True)
  with LOG.open('a',encoding='utf-8') as f:f.write(line+'\n')
def save_state():
 with LOCK:
  temp=STATE.with_suffix('.tmp')
  temp.write_text(json.dumps({'updated_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'files':STATUS},indent=2),encoding='utf-8')
  temp.replace(STATE)
def digest(path,algorithm,git=False):
 h=hashlib.new(algorithm)
 if git:h.update(('blob '+str(path.stat().st_size)+'\0').encode())
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def valid(p,item):
 return p.is_file() and p.stat().st_size==item['size'] and digest(p,item['algorithm'],item.get('git_blob',False))==item['digest']
def fetch(item):
 p=ROOT/item['relative_path']; p.parent.mkdir(parents=True,exist_ok=True)
 partial=p.with_name(p.name+'.part')
 key=item['relative_path']
 with LOCK: STATUS[key]={'status':'checking','expected_bytes':item['size']};save_state()
 if valid(p,item):
  with LOCK: STATUS[key].update(status='verified',bytes=p.stat().st_size);save_state()
  emit('VERIFIED existing '+key);return
 if p.exists():raise RuntimeError('Unverified final file exists; refusing to overwrite '+str(p))
 if partial.exists() and partial.stat().st_size>item['size']:raise RuntimeError('Oversized partial file '+str(partial))
 emit('START '+key+' expected_bytes='+str(item['size']))
 cmd=['curl','--fail','--location','--silent','--show-error','--continue-at','-','--retry','5','--retry-all-errors','--retry-delay','3','--connect-timeout','30','--max-time','3600','--speed-time','180','--speed-limit','1024','--output',str(partial),item['url']]
 errpath=ROOT/'logs'/(p.name+'.curl.log')
 with errpath.open('a',encoding='utf-8') as err:
  proc=subprocess.Popen(cmd,stdout=subprocess.DEVNULL,stderr=err)
  last=-1
  while proc.poll() is None:
   size=partial.stat().st_size if partial.exists() else 0
   with LOCK:STATUS[key].update(status='downloading',bytes=size);save_state()
   if size!=last:emit('PROGRESS '+key+' '+str(size)+'/'+str(item['size']));last=size
   if shutil.disk_usage(ROOT).free<RESERVE:
    proc.terminate();proc.wait();raise RuntimeError('Free disk reserve reached')
   time.sleep(15)
  if proc.returncode:raise RuntimeError('curl exit '+str(proc.returncode)+'; see '+str(errpath))
 with LOCK:STATUS[key]['status']='verifying';save_state()
 if not valid(partial,item):raise RuntimeError('Size or checksum mismatch: '+key)
 partial.replace(p)
 with LOCK:STATUS[key].update(status='verified',bytes=p.stat().st_size,checksum=item['digest']);save_state()
 emit('VERIFIED '+key)

def auxiliary():
 dest=ROOT/'materials/source/rlds_dataset_builder'
 if not dest.exists():subprocess.run(['git','clone','--depth','1','https://github.com/kpertsch/rlds_dataset_builder.git',str(dest)],check=True,timeout=180)
 sha=subprocess.check_output(['git','-C',str(dest),'rev-parse','HEAD'],text=True).strip()
 (ROOT/'materials/metadata/rlds-source.json').write_text(json.dumps({'url':'https://github.com/kpertsch/rlds_dataset_builder','commit':sha},indent=2),encoding='utf-8')
 docs={
 'isaac-sim-6.0-download.html':'https://docs.isaacsim.omniverse.nvidia.com/6.0.0/installation/download.html',
 'isaac-sim-6.0-python-install.html':'https://docs.isaacsim.omniverse.nvidia.com/6.0.0/installation/install_python.html',
 'isaac-sim-6.0-requirements.html':'https://docs.isaacsim.omniverse.nvidia.com/6.0.0/installation/requirements.html',
 }
 for name,url in docs.items():
  with urllib.request.urlopen(url,timeout=45) as r:data=r.read()
  (ROOT/'materials/docs'/name).write_bytes(data)
 refs={'robot':'myCobot 280 Pi','gripper':'official adaptive gripper','robot_urdf':'materials/source/mycobot_ros2/mycobot_description/urdf/mycobot_280_pi/mycobot_280_pi_adaptive_gripper.urdf','camera':{'mount':'eye_to_hand','resolution':[640,480],'pose':'configure and validate during scene setup'},'scene':{'units':'metres','objects':['primitive table','primitive block','placement region'],'status':'configuration template only; not a running scene'},'control':{'arm_dof':6,'gripper_command_dof':1,'mimic_joints':'preserve official URDF mimic relationships; validate after Isaac import'}}
 (ROOT/'configs/scene-preparation-template.json').write_text(json.dumps(refs,indent=2),encoding='utf-8')
 ov=ROOT/'materials/source/openvla'
 for name in ['pyproject.toml','requirements-min.txt']:
  if (ov/name).exists():shutil.copyfile(ov/name,ROOT/'materials/metadata'/('openvla-upstream-'+name))
 (ROOT/'materials/TRAINING_ENVIRONMENT.md').write_text('''# Training environment preparation
Original OpenVLA dependency specifications are saved beside this note and remain unmodified.
The upstream baseline uses Python 3.10 and older PyTorch versions. These are reference requirements, not a verified Blackwell installation lock.
Do not blindly install the old upstream PyTorch build on RTX PRO 6000 Blackwell. Select and verify a compatible CUDA/PyTorch build during installation.
Use an environment separate from Isaac Sim. No dependencies have been installed in this preparation phase.
Model revision: '''+REV+'\nCustom data conversion example: materials/source/rlds_dataset_builder\n',encoding='utf-8')
 (ROOT/'materials/SIMULATION_ENVIRONMENT.md').write_text('''# Simulation environment preparation
Isaac Sim version: 6.0.0 Linux x86_64 standalone distribution.
Keep the installer compressed until storage is expanded.
Use the Python/runtime shipped with the standalone distribution. Do not merge OpenVLA training dependencies into it.
The official download, requirements and Python installation pages are saved in materials/docs.
Robot: myCobot 280 Pi with official adaptive gripper. Configure mimic joints, drives, collision and physics after URDF import; downloaded URDF is not a finished simulation.
No simulator or host drivers have been installed or modified.
''',encoding='utf-8')
 emit('AUXILIARY complete: RLDS example, official docs, separate dependency specifications, scene template')

def main():
 emit('JOB_START download preparation only; no installs, training or archive extraction')
 meta=json.loads((ROOT/'materials/metadata/openvla-7b-metadata.json').read_text())
 if meta['sha']!=REV:raise RuntimeError('Unexpected model metadata revision')
 items=[]
 for s in meta['siblings']:
  n=s['rfilename']
  if pathlib.PurePosixPath(n).is_absolute() or '..' in pathlib.PurePosixPath(n).parts:raise RuntimeError('Unsafe model path')
  lfs=s.get('lfs')
  items.append({'relative_path':'models/openvla-7b/'+n,'size':s['size'],'url':'https://huggingface.co/openvla/openvla-7b/resolve/'+REV+'/'+n+'?download=true','algorithm':'sha256' if lfs else 'sha1','digest':lfs['sha256'] if lfs else s['blobId'],'git_blob':not bool(lfs)})
 items.append({'relative_path':'materials/installers/isaac-sim-standalone-6.0.0-linux-x86_64.zip','size':13080485926,'url':'https://downloads.isaacsim.nvidia.com/isaac-sim-standalone-6.0.0-linux-x86_64.zip','algorithm':'md5','digest':'40ec5248271a0c2e7bc03f1ae725ca4c'})
 allocated=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
 remaining=sum(max(0,i['size']-(ROOT/i['relative_path']).stat().st_size) if (ROOT/i['relative_path']).is_file() else max(0,i['size']-((ROOT/i['relative_path']).with_name(pathlib.Path(i['relative_path']).name+'.part').stat().st_size if (ROOT/i['relative_path']).with_name(pathlib.Path(i['relative_path']).name+'.part').exists() else 0)) for i in items)
 if allocated+remaining+RESERVE>BUDGET:raise RuntimeError('Preparation would exceed 70 GB budget including reserve')
 if remaining+RESERVE>shutil.disk_usage(ROOT).free:raise RuntimeError('Insufficient free disk')
 MANIFEST.write_text(json.dumps({'model_revision':REV,'budget_bytes':BUDGET,'reserve_bytes':RESERVE,'files':items},indent=2),encoding='utf-8')
 emit('BUDGET_OK current_bytes='+str(allocated)+' additional_bytes='+str(remaining))
 failures=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  futures={pool.submit(fetch,i):i for i in items}
  for future in concurrent.futures.as_completed(futures):
   item=futures[future]
   try:future.result()
   except Exception as e:
    key=item['relative_path'];failures.append(key)
    with LOCK:STATUS[key]={'status':'failed','error':str(e),'expected_bytes':item['size']};save_state()
    emit('FAILED '+key+' '+str(e))
 try:auxiliary()
 except Exception as e:failures.append('auxiliary');emit('FAILED auxiliary '+str(e))
 count=sum(v.get('status')=='verified' for v in STATUS.values())
 report='# Resource preparation result\n\nVerified downloads: '+str(count)+'/'+str(len(items))+'\n\n'
 report+='Model: openvla/openvla-7b @ '+REV+'\nIsaac Sim: 6.0.0 Linux x86_64; official MD5 checked.\nRobot: myCobot 280 Pi + official adaptive gripper.\n\n'
 report+='No installation, training, data collection or large archive extraction was performed.\n\n'
 report+='Failures/pending: '+(', '.join(failures) if failures else 'none')+'\n\n'
 report+='See materials/metadata/download-manifest.json for pinned URLs, expected sizes and checksums; download-status.json for per-file outcomes; logs/resource-download.log for commands and progress.\n'
 (ROOT/'materials/DOWNLOAD_REPORT.md').write_text(report,encoding='utf-8')
 emit('JOB_END verified='+str(count)+'/'+str(len(items))+' failures='+str(failures))
 return 1 if failures else 0
if __name__=='__main__':
 try:sys.exit(main())
 except Exception as e:emit('JOB_FATAL '+repr(e));sys.exit(1)
