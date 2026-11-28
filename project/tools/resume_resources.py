
import importlib.util,pathlib,urllib.request,json,time,concurrent.futures,os,re,sys
ROOT=pathlib.Path('/root/autodl-tmp/vla-project')
spec=importlib.util.spec_from_file_location('original_preparation',ROOT/'tools/prepare_resources.py')
job=importlib.util.module_from_spec(spec);spec.loader.exec_module(job)
TURBO='http://10.37.1.23:12798'
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy']:os.environ.pop(k,None)
os.environ.update(http_proxy=TURBO,https_proxy=TURBO,REQUESTS_CA_BUNDLE='/etc/ssl/certs/ca-certificates.crt',SSL_CERT_FILE='/etc/ssl/certs/ca-certificates.crt')
direct=urllib.request.build_opener(urllib.request.ProxyHandler({}))
accelerated=urllib.request.build_opener(urllib.request.ProxyHandler({'http':TURBO,'https':TURBO}))
CHUNK=8*1024*1024
def smart_open(req,timeout=45):
 url=req.full_url if hasattr(req,'full_url') else req
 opener=accelerated if any(h in url for h in ['github.com','githubusercontent.com','huggingface.co']) else direct
 return opener.open(req,timeout=timeout)
job.urllib.request.urlopen=smart_open
def ranges(item,start,end):
 url=item['url']
 if 'huggingface.co/' in url:
  routes=[('HF-mirror',url.replace('huggingface.co/','hf-mirror.com/'),direct),('AutoDL-academic',url,accelerated)]
 else:routes=[('NVIDIA-direct',url,direct)]
 errors=[]
 for attempt in range(8):
  route,url,opener=routes[attempt%len(routes)]
  try:
   req=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}','User-Agent':'VLA-resource-preparation/1.0','Accept-Encoding':'identity'})
   with opener.open(req,timeout=45) as response:
    expected=f'bytes {start}-{end}/{item["size"]}'
    if response.status!=206 or response.headers.get('Content-Range')!=expected:
     raise RuntimeError('Range response mismatch: '+str(response.status)+' '+str(response.headers.get('Content-Range')))
    data=response.read(end-start+2)
   if len(data)!=end-start+1:raise RuntimeError('Incomplete range')
   return data,route
  except Exception as e:
   errors.append(type(e).__name__+': '+str(e))
   job.emit('RETRY_RANGE '+item['relative_path']+' route='+route+' offset='+str(start)+' attempt='+str(attempt+1)+' reason='+str(e)[:150])
   time.sleep(min(2*(attempt+1),15))
 raise RuntimeError('Range retries exhausted: '+'; '.join(errors[-2:]))
def fetch(item):
 p=ROOT/item['relative_path'];p.parent.mkdir(parents=True,exist_ok=True)
 part=p.with_name(p.name+'.part');key=item['relative_path']
 with job.LOCK:
  job.STATUS[key]={'status':'checking','expected_bytes':item['size'],'bytes':part.stat().st_size if part.exists() else 0};job.save_state()
 if job.valid(p,item):
  with job.LOCK:job.STATUS[key].update(status='verified',bytes=p.stat().st_size,speed_mib_s=0);job.save_state()
  job.emit('VERIFIED existing '+key);return
 if p.exists():raise RuntimeError('Unverified final exists; kept unchanged')
 n=part.stat().st_size if part.exists() else 0
 if n>item['size']:raise RuntimeError('Partial exceeds expected size; kept unchanged')
 job.emit('RESUME '+key+' offset='+str(n)+' HTTP/1.1 range chunks; no truncation')
 started=time.monotonic();initial=n
 with part.open('ab') as output,concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
  while n<item['size']:
   if job.shutil.disk_usage(ROOT).free<job.RESERVE:raise RuntimeError('Disk reserve reached')
   batch=[]
   for i in range(3):
    start=n+i*CHUNK
    if start>=item['size']:break
    end=min(item['size']-1,start+CHUNK-1)
    batch.append((start,end,pool.submit(ranges,item,start,end)))
   for start,end,future in batch:
    data,route=future.result()
    if n!=start:raise RuntimeError('Non-contiguous append prevented')
    previous=n;t=time.monotonic()
    output.write(data);output.flush();os.fsync(output.fileno());n+=len(data)
    avg=(n-initial)/max(time.monotonic()-started,0.01)/1024**2
    with job.LOCK:
     job.STATUS[key].update(status='downloading',bytes=n,speed_mib_s=round(avg,3),route=route,retry_mode='bounded ranges; append only');job.save_state()
    job.emit(f'PROGRESS {key} {n}/{item["size"]} {100*n/item["size"]:.2f}% avg={avg:.2f} MiB/s route={route}')
 with job.LOCK:job.STATUS[key].update(status='verifying',speed_mib_s=0);job.save_state()
 if not job.valid(part,item):raise RuntimeError('Integrity mismatch; partial kept for diagnosis')
 part.replace(p)
 with job.LOCK:job.STATUS[key].update(status='verified',bytes=n,speed_mib_s=0,checksum=item['digest']);job.save_state()
 job.emit('VERIFIED '+key+' '+item['algorithm']+'='+item['digest'])
job.fetch=fetch
job.emit('REPAIRED download worker: PC tunnel removed; HTTP/1.1 bounded ranges; partial files append-only')
try:sys.exit(job.main())
except Exception as e:job.emit('JOB_FATAL '+repr(e));sys.exit(1)
