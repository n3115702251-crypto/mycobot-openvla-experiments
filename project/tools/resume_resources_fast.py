
import datetime,email.utils,importlib.util,json,os,pathlib,re,sys,threading,time,urllib.error,urllib.request
ROOT=pathlib.Path('/root/autodl-tmp/vla-project')
spec=importlib.util.spec_from_file_location('download_job',ROOT/'tools/prepare_resources.py')
job=importlib.util.module_from_spec(spec)
spec.loader.exec_module(job)
for k in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):
 os.environ.pop(k,None)
DIRECT=urllib.request.build_opener(urllib.request.ProxyHandler({}))
SEGMENT=64*1024*1024
CHUNK=1024*1024
rate_lock=threading.Lock()
rate_deadline=0
def cooldown():
 while True:
  with rate_lock: delay=rate_deadline-time.monotonic()
  if delay<=0:return
  time.sleep(min(5,delay))
def backoff(exc,failures):
 global rate_deadline
 if isinstance(exc,urllib.error.HTTPError) and exc.code==429:
  retry=exc.headers.get('Retry-After','')
  try: wait=max(60,float(retry))
  except ValueError:
   try:wait=max(60,(email.utils.parsedate_to_datetime(retry)-datetime.datetime.now(datetime.timezone.utc)).total_seconds())
   except Exception:wait=60
  with rate_lock:rate_deadline=max(rate_deadline,time.monotonic()+wait)
  return wait
 return min(5*failures,60)
def fetch(item):
 key=item['relative_path'];p=ROOT/key;part=p.with_name(p.name+'.part');total=item['size']
 if job.valid(p,item):
  with job.LOCK:job.STATUS[key]={'status':'verified','expected_bytes':total,'bytes':total,'checksum':item['digest']};job.save_state()
  job.emit('VERIFIED existing '+key);return
 if p.exists():raise RuntimeError('Unverified final file retained: '+key)
 p.parent.mkdir(parents=True,exist_ok=True)
 n=part.stat().st_size if part.exists() else 0
 if n>total:raise RuntimeError('Oversized partial retained: '+key)
 url=item['url'].replace('https://huggingface.co/','https://hf-mirror.com/')
 route='HF-mirror' if 'hf-mirror.com/' in url else 'NVIDIA-direct'
 start=n;started=last=time.monotonic();last_bytes=n;failures=0
 def status(state='downloading',rate=0):
  with job.LOCK:
   job.STATUS[key]={'status':state,'expected_bytes':total,'bytes':n,'speed_mib_s':round(rate,3),'route':route,'retry_mode':'64 MiB streaming ranges; append only'};job.save_state()
 status()
 job.emit(f'RESUME {key} offset={n} route={route} segment=64 MiB; streaming append')
 with part.open('ab',buffering=0) as f:
  while n<total:
   if job.shutil.disk_usage(ROOT).free<job.RESERVE:raise RuntimeError('Free disk reserve reached')
   cooldown()
   before=n;end=min(total-1,n+SEGMENT-1)
   req=urllib.request.Request(url,headers={'Range':f'bytes={n}-{end}','Accept-Encoding':'identity','User-Agent':'VLA-resource-preparation/2.0'})
   try:
    with DIRECT.open(req,timeout=25) as r:
     content=r.headers.get('Content-Range','')
     if r.status!=206 or content!=f'bytes {n}-{end}/{total}':raise RuntimeError('Unexpected response range: '+str(r.status)+' '+content)
     while n<=end:
      b=r.read(min(CHUNK,end-n+1))
      if not b:raise RuntimeError('Unexpected end of range')
      f.write(b);n+=len(b)
      t=time.monotonic()
      if t-last>=5 or n==total:
       rate=(n-last_bytes)/max(t-last,.001)/1024**2
       status(rate=rate)
       avg=(n-start)/max(t-started,.001)/1024**2
       job.emit(f'PROGRESS {key} {n}/{total} {100*n/total:.2f}% rate={rate:.2f} MiB/s avg={avg:.2f} MiB/s route={route}')
       last=t;last_bytes=n
     os.fsync(f.fileno())
    failures=0
   except Exception as exc:
    failures=1 if n>before else failures+1
    status('retrying')
    wait=backoff(exc,failures)
    job.emit(f'RETRY {key} kept_bytes={n} wait={wait:.0f}s reason={str(exc)[:160]}')
    if failures>=8:raise RuntimeError('Eight failures without progress; partial retained') from exc
    time.sleep(wait)
 status('verifying')
 if not job.valid(part,item):raise RuntimeError('Integrity check failed; partial retained: '+key)
 part.replace(p)
 with job.LOCK:job.STATUS[key].update(status='verified',checksum=item['digest']);job.save_state()
 job.emit('VERIFIED '+key+' '+item['algorithm']+'='+item['digest'])
job.fetch=fetch
job.emit('RESUME_AFTER_PAUSE using measured HF mirror; preserve all partial files; 64 MiB requests with 429 cooldown')
try:sys.exit(job.main())
except Exception as e:job.emit('JOB_FATAL '+repr(e));sys.exit(1)
