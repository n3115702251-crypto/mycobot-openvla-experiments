"""Create and verify reproducible content-addressed OpenVLA archive shards."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import struct
import tarfile
import time

PROJECT=Path("/root/autodl-tmp/vla-project").resolve()
ARCHIVE=PROJECT.parent/"vla-archive-20261128"
DATA_REPO="jklrc/mycobot-openvla-experiments"
MODEL_REPO="jklrc/mycobot-openvla-adapters"
RESUME={
 "runs/mycobot-expert-filter-v2-continuous/checkpoints/step-00025200",
 "runs/mycobot-expert-filter-v2-continuous/checkpoints/step-00026944",
 "runs/mycobot-retreat-training-25200/checkpoints/step-00026400",
}
STAGE=PROJECT.parent/"vla-archive-20261128"/"staging"
SECRET_PATTERN=re.compile(rb"(?:hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}|Bearer\s+[A-Za-z0-9._~-]{20,}|-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----)")
TEXT_EXT={".py",".json",".jsonl",".csv",".log",".txt",".md",".yaml",".yml",".toml",".sh",".ps1",".cmd",".usda",".xml",".urdf"}
REPORT_SKIP={"codex-session-2026-11-04.md"}
SMALL_LIMIT=40*1024**2

def digest(path):
 value=hashlib.sha256()
 with path.open("rb") as stream:
  for block in iter(lambda:stream.read(4*1024**2),b""):
   value.update(block)
 return value.hexdigest()

def dump(path,data):
 tmp=path.with_name(path.name+".partial")
 tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
 tmp.replace(path)

def root_db():
 con=sqlite3.connect(ARCHIVE/"inventory.sqlite3")
 con.row_factory=sqlite3.Row
 return con

def files_under(folder):
 for current,dirs,files in os.walk(folder,followlinks=False):
  dirs[:]=sorted(x for x in dirs if x not in {".git","__pycache__",".cache","node_modules"})
  for name in sorted(files):
   path=Path(current)/name
   if not path.is_symlink() and path.is_file():yield path

def safetensors_check(path):
 with path.open("rb") as f:
  n=struct.unpack("<Q",f.read(8))[0]
  entries=json.loads(f.read(n))
 max_end=max(row["data_offsets"][1] for name,row in entries.items() if name!="__metadata__")
 if n+8+max_end!=path.stat().st_size:raise RuntimeError("Invalid adapter: "+str(path))

def metadata_ok(path):
 if path.suffix==".json":
  json.loads(path.read_text())
 if path.suffix.lower() in (".jpg",".jpeg",".png"):
  from PIL import Image
  with Image.open(path) as im:
   im.verify()

def inventory():
 ARCHIVE.mkdir(exist_ok=True)
 if (ARCHIVE/"inventory.sqlite3").exists():raise RuntimeError("Inventory already exists")
 record={}
 aliases=[]
 episodes=[]
 checkpoints=[]
 def include(path,repo,why,logical=None):
  resolved=path.resolve(strict=True)
  if not resolved.is_relative_to(PROJECT):raise RuntimeError("Outside project: "+str(path))
  rel=resolved.relative_to(PROJECT).as_posix()
  logical=(logical or path).relative_to(PROJECT).as_posix()
  if logical!=rel:aliases.append((logical,rel))
  previous=record.get(rel)
  if previous:
   if previous["repo"]!=repo:raise RuntimeError("Mixed archive destinations "+rel)
   return
  st=resolved.stat()
  record[rel]={"path":rel,"size":st.st_size,"mtime":st.st_mtime_ns,"repo":repo,"why":why}
 def episode(path,why):
  data=json.loads(path.read_text())
  if path.parent.name.endswith(".partial"):return
  include(path,"dataset",why)
  for step in data["steps"]:
   name=step["image"]
   if Path(name).name!=name:raise RuntimeError("Unsafe episode frame name")
   include(path.parent/name,"dataset",why)
  episodes.append({"logical":path.relative_to(PROJECT).as_posix(),"physical":path.resolve().relative_to(PROJECT).as_posix(),
       "split":data["split"],"shape":data["shape"],"seed":data["seed"],"success":data.get("success"),
       "frames":len(data["steps"]),"source":data.get("source"),"category":why})
 for name in ("mycobot-expert-v2","mycobot-expert-160","mycobot-mixed-180-rim-20261114","mycobot-mixed-180-rim-expert-filter-v2"):
  folder=PROJECT/"data"/name/"episodes"
  for f in sorted(folder.glob("*/episode.json")):episode(f,name)
 for parent in ("runs","checks"):
  folder=PROJECT/parent
  for f in files_under(folder):
   rel=f.relative_to(PROJECT).as_posix()
   if "checkpoints/" in rel or "history-checkpoints/" in rel or "placement-checkpoints/" in rel:
    if f.name=="adapter_model.safetensors":
     cp=f.parent
     safetensors_check(f)
     for item in cp.iterdir():
      if not item.is_file() or item.name.endswith(".partial"):continue
      if item.name in ("optimizer.pt","random-state.pt") and cp.relative_to(PROJECT).as_posix() not in RESUME:continue
      if item.suffix==".pyc":continue
      include(item,"model","adapter")
     checkpoints.append({"path":cp.relative_to(PROJECT).as_posix(),"resume":cp.relative_to(PROJECT).as_posix() in RESUME})
    elif f.suffix in TEXT_EXT and f.stat().st_size<SMALL_LIMIT and not any(f.parent.glob("adapter_model.safetensors")):
     include(f,"dataset","metrics")
    continue
   if f.name.endswith((".pid",".partial",".sqlite3-journal",".sqlite3-wal",".sqlite3-shm")):continue
   if f.suffix in TEXT_EXT or f.suffix.lower() in {".jpg",".jpeg",".png",".mp4",".zip",".sqlite3",".db"}:
    include(f,"dataset","evaluation")
 for parent in ("data","logs","configs","tools"):
  for f in files_under(PROJECT/parent):
   if parent=="data" and ("episodes" in f.relative_to(PROJECT/"data").parts or f.suffix in {".jpg",".jpeg",".png"}):continue
   if f.name.endswith((".pid",".partial")):continue
   if f.name in {"accounts.dpapi"}:continue
   if f.suffix in TEXT_EXT and f.stat().st_size<SMALL_LIMIT:include(f,"dataset","reproducibility")
   elif parent in ("configs","tools") and f.suffix in {".sqlite3",".db"}:include(f,"dataset","monitor_history")
 # Derived asset state is small and needed for exact scene reconstruction.
 for f in files_under(PROJECT/"assets"):include(f,"dataset","scene_assets")
 if len(checkpoints)!=41:raise RuntimeError("Expected 41 adapters, got "+str(len(checkpoints)))
 if sum(c["resume"] for c in checkpoints)!=3:raise RuntimeError("Resume checkpoints mismatch")
 raw=list(record.values())
 print("SCANNED",len(raw),"logical_aliases",len(aliases),"bytes",sum(x["size"] for x in raw),flush=True)
 def inspect(row):
  path=PROJECT/row["path"]
  metadata_ok(path)
  if path.suffix in TEXT_EXT and row["size"]<SMALL_LIMIT:
   body=path.read_bytes()
   if SECRET_PATTERN.search(body):
    raise RuntimeError("Potential credential in archive source "+row["path"])
  return row,digest(path)
 con=root_db()
 con.executescript("""
 CREATE TABLE files(path TEXT PRIMARY KEY,size INTEGER,mtime INTEGER,sha256 TEXT,repo TEXT,why TEXT,shard TEXT);
 CREATE TABLE aliases(logical TEXT PRIMARY KEY,physical TEXT);
 CREATE TABLE shards(name TEXT PRIMARY KEY,repo TEXT,files INTEGER,content_bytes INTEGER,size INTEGER,sha256 TEXT,status TEXT DEFAULT 'planned');
 """)
 total=0
 with ThreadPoolExecutor(max_workers=4) as executor:
  for row,checksum in executor.map(inspect,raw):
   con.execute("INSERT INTO files VALUES (?,?,?,?,?,?,NULL)",(row["path"],row["size"],row["mtime"],checksum,row["repo"],row["why"]))
   total+=1
   if total%2000==0:
    con.commit()
    print("HASHED_AND_VALIDATED",total,len(raw),flush=True)
 con.executemany("INSERT OR IGNORE INTO aliases VALUES (?,?)",aliases)
 con.commit()
 con.execute("CREATE INDEX IF NOT EXISTS files_repo_sha ON files(repo,sha256)")
 con.commit()
 for repo in ("dataset","model"):
  # Identical bytes are stored once; the restore map re-materializes each path.
  objects=list(con.execute("SELECT sha256,MIN(path) AS path,MAX(size) AS size FROM files WHERE repo=? GROUP BY sha256 ORDER BY path",(repo,)))
  batch=[];amount=0;index=0
  def flush():
   nonlocal batch,amount,index
   if not batch:return
   index+=1;name=f"{repo}-{index:04d}.tar"
   con.execute("INSERT INTO shards(name,repo,files,content_bytes) VALUES (?,?,?,?)",(name,repo,len(batch),amount))
   for obj in batch:
    con.execute("UPDATE files SET shard=? WHERE repo=? AND sha256=?",(name,repo,obj["sha256"]))
   batch=[];amount=0
  for obj in objects:
   if batch and amount+obj["size"]+2048>1024**3:flush()
   batch.append(obj);amount+=obj["size"]+2048
  flush()
 con.commit()
 stats={repo:dict(con.execute("SELECT COUNT(*) AS files,SUM(size) AS bytes FROM files WHERE repo=?",(repo,)).fetchone()) for repo in ("dataset","model")}
 dump(ARCHIVE/"summary.json",{"date":"2026-11-28","source_root":str(PROJECT),"repositories":{"dataset":DATA_REPO,"model":MODEL_REPO},"checkpoint_count":len(checkpoints),"resume_count":3,"logical_aliases":len(aliases),"files":stats,"episodes":len(episodes)})
 dump(ARCHIVE/"checkpoints.json",checkpoints)
 dump(ARCHIVE/"episode-collections.json",episodes)
 export(con)
 print("INVENTORY_COMPLETE",json.dumps(stats),flush=True)

def export(con):
 out=ARCHIVE/"manifests";out.mkdir(exist_ok=True)
 with (out/"files.jsonl").open("w") as stream:
  for row in con.execute("SELECT path,size,sha256,repo,why,shard FROM files ORDER BY path"):
   stream.write(json.dumps(dict(row),ensure_ascii=False)+"\n")
 with (out/"aliases.jsonl").open("w") as stream:
  for row in con.execute("SELECT logical,physical FROM aliases ORDER BY logical"):
   stream.write(json.dumps(dict(row),ensure_ascii=False)+"\n")
 dump(out/"shards.json",[dict(r) for r in con.execute("SELECT * FROM shards ORDER BY name")])

def build(name):
 if not re.fullmatch(r"(?:dataset|model)-\d{4}\.tar",name):raise ValueError("Invalid shard name")
 con=root_db()
 shard=con.execute("SELECT * FROM shards WHERE name=?",(name,)).fetchone()
 if shard is None:raise ValueError("Unknown shard")
 STAGE.mkdir(exist_ok=True)
 destination=STAGE/name
 if destination.is_file() and shard["sha256"] and digest(destination)==shard["sha256"]:
  print(json.dumps({"name":name,"path":str(destination),"bytes":destination.stat().st_size,"sha256":shard["sha256"]}),flush=True);return
 if shutil.disk_usage(STAGE).free<3*1024**3:raise RuntimeError("Insufficient staging space")
 partial=destination.with_suffix(".tar.partial")
 entries=con.execute("SELECT sha256,MIN(path) AS path,MAX(size) AS size,MAX(mtime) AS mtime FROM files WHERE shard=? GROUP BY sha256 ORDER BY path",(name,)).fetchall()
 with tarfile.open(partial,"w",format=tarfile.PAX_FORMAT) as bundle:
  for row in entries:
   source=PROJECT/row["path"]
   st=source.stat()
   if st.st_size!=row["size"] or digest(source)!=row["sha256"]:raise RuntimeError("Source changed "+row["path"])
   arc=tarfile.TarInfo("objects/"+row["sha256"])
   arc.size=st.st_size;arc.mode=0o644;arc.mtime=0
   with source.open("rb") as stream:bundle.addfile(arc,stream)
 checksum=digest(partial);size=partial.stat().st_size
 with tarfile.open(partial,"r") as bundle:
  members=bundle.getmembers()
  if len(members)!=len(entries):raise RuntimeError("Shard count mismatch")
 partial.replace(destination)
 con.execute("UPDATE shards SET size=?,sha256=?,status='staged' WHERE name=?",(size,checksum,name));con.commit()
 export(con)
 print(json.dumps({"name":name,"path":str(destination),"bytes":size,"sha256":checksum}),flush=True)

if __name__=="__main__":
 cli=argparse.ArgumentParser()
 cli.add_argument("action",choices=["inventory","build","export"])
 cli.add_argument("name",nargs="?")
 a=cli.parse_args()
 if a.action=="inventory":inventory()
 elif a.action=="build":build(a.name)
 else:export(root_db())

