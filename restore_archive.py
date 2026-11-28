"""Restore the public OpenVLA archive into a fresh directory."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import urllib.request

REPOSITORIES={"dataset":"jklrc/mycobot-openvla-experiments","model":"jklrc/mycobot-openvla-adapters"}
def fetch(repo_type,repository,relative,target,revision):
 prefix="datasets/" if repo_type=="dataset" else ""
 target.parent.mkdir(parents=True,exist_ok=True)
 url=f"https://huggingface.co/{prefix}{repository}/resolve/{revision}/{relative}?download=true"
 with urllib.request.urlopen(url,timeout=120) as response,target.open("wb") as stream:
  shutil.copyfileobj(response,stream,4*1024**2)
def checksum(path):
 result=hashlib.sha256()
 with path.open("rb") as stream:
  for block in iter(lambda:stream.read(4*1024**2),b""):result.update(block)
 return result.hexdigest()
def main():
 parser=argparse.ArgumentParser()
 parser.add_argument("--output",type=Path,required=True)
 parser.add_argument("--dataset-revision",default="main")
 parser.add_argument("--model-revision",default="main")
 parser.add_argument("--kind",choices=("all","dataset","model"),default="all")
 args=parser.parse_args()
 destination=args.output.resolve()
 destination.mkdir(parents=True,exist_ok=True)
 meta=destination/".archive-restore"
 meta.mkdir(exist_ok=True)
 for name in ("files.jsonl","aliases.jsonl","shards.json"):
  fetch("dataset",REPOSITORIES["dataset"],"manifests/"+name,meta/name,args.dataset_revision)
 rows=[json.loads(line) for line in (meta/"files.jsonl").read_text().splitlines()]
 aliases=[json.loads(line) for line in (meta/"aliases.jsonl").read_text().splitlines()]
 shards=json.loads((meta/"shards.json").read_text())
 def safe(relative):
  p=(destination/relative).resolve()
  if not p.is_relative_to(destination):raise ValueError("Unsafe restore path")
  return p
 for shard in shards:
  kind=shard["repo"]
  if args.kind!="all" and kind!=args.kind:continue
  target=meta/shard["name"]
  fetch(kind,REPOSITORIES[kind],"shards/"+shard["name"],target,args.dataset_revision if kind=="dataset" else args.model_revision)
  assert target.stat().st_size==shard["size"] and checksum(target)==shard["sha256"]
  mapping={}
  for row in rows:
   if row["shard"]==shard["name"]:mapping.setdefault(row["sha256"],[]).append(row)
  seen=set()
  with tarfile.open(target,"r|") as archive:
   for member in archive:
    assert member.isfile() and member.name.startswith("objects/")
    digest=member.name[8:]
    assert digest in mapping
    entry=mapping[digest][0]
    path=safe(entry["path"]);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError("Restore destination is not empty: "+str(path))
    with path.open("xb") as out:shutil.copyfileobj(archive.extractfile(member),out,4*1024**2)
    assert path.stat().st_size==entry["size"] and checksum(path)==digest
    for other in mapping[digest][1:]:
     copy=safe(other["path"]);copy.parent.mkdir(parents=True,exist_ok=True)
     if copy.exists():raise FileExistsError(str(copy))
     shutil.copyfile(path,copy)
    seen.add(digest)
  assert seen==set(mapping)
  target.unlink()
  print("RESTORED",shard["name"],flush=True)
 # Recreate dataset views through relative links where supported; copy otherwise.
 for row in aliases:
  target=safe(row["physical"]);link=safe(row["logical"])
  if not target.is_file() or link==target:continue
  link.parent.mkdir(parents=True,exist_ok=True)
  if link.exists():continue
  try:
   import os
   link.symlink_to(os.path.relpath(target,link.parent))
  except OSError:shutil.copyfile(target,link)
 print("RESTORE_COMPLETE",destination)
if __name__=="__main__":main()

