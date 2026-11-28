import concurrent.futures,logging,runpy,sys,threading,time,re
from pathlib import Path
import huggingface_hub.lfs as lfs
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
original=lfs._upload_parts_iteratively
def bounded_parts(operation,sorted_parts_urls,chunk_size):
 if not isinstance(operation.path_or_fileobj,(str,Path)):
  return original(operation=operation,sorted_parts_urls=sorted_parts_urls,chunk_size=chunk_size)
 total_parts=len(sorted_parts_urls)
 done=0
 lock=threading.Lock()
 started=time.monotonic()
 def part(index):
  nonlocal done
  # Each worker opens its own handle. SliceFileObj never shares a handle between threads.
  with operation.as_file(with_tqdm=False) as handle:
   with lfs.SliceFileObj(handle,seek_from=chunk_size*index,read_limit=chunk_size) as view:
    response=lfs.http_backoff("PUT",sorted_parts_urls[index],data=view,timeout=(15,120))
    lfs.hf_raise_for_status(response)
  with lock:
   done+=1
   print(time.strftime("%Y-%m-%d %H:%M:%S"),"UPLOAD_PART",Path(operation.path_or_fileobj).name,done,total_parts,flush=True)
  return response.headers
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
  # map preserves multipart order for the official completion payload.
  headers=list(pool.map(part,range(total_parts)))
 print(time.strftime("%Y-%m-%d %H:%M:%S"),"MULTIPART_FINISHED",Path(operation.path_or_fileobj).name,"MiB/s",round(operation.upload_info.size/1024**2/(time.monotonic()-started),2),flush=True)
 return headers
lfs._upload_parts_iteratively=bounded_parts
print(time.strftime("%Y-%m-%d %H:%M:%S"),"BOUNDED_MULTIPART_UPLOAD",3,flush=True)
try:
 runpy.run_path("/root/autodl-tmp/vla-archive-20261128/direct-upload.py",run_name="__main__")
except Exception as exc:
 message=re.sub(r"https?://\S+","<URL>",str(exc))
 message=re.sub(r"(?:hf_|ghp_|github_pat_)[A-Za-z0-9_]{20,}","<REDACTED>",message)
 print(time.strftime("%Y-%m-%d %H:%M:%S"),"UPLOAD_STOPPED",type(exc).__name__,message[:500],flush=True)
 raise SystemExit(1)

