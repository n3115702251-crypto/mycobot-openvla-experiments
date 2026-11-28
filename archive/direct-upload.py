"""Upload archive shards and compare official platform size and LFS SHA-256."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import time
import urllib.request
import sqlite3
from huggingface_hub import HfApi

ROOT=Path("/root/autodl-tmp/vla-archive-20261128")
REPOS={"dataset":"jklrc/mycobot-openvla-experiments","model":"jklrc/mycobot-openvla-adapters"}
def save(path,obj):
 tmp=path.with_suffix(path.suffix+".partial")
 tmp.write_text(json.dumps(obj,indent=2)+"\n")
 tmp.replace(path)

def log(*a):print(time.strftime("%Y-%m-%d %H:%M:%S"),*a,flush=True)

def run():
 credential=ROOT/"credentials.json"
 if not credential.exists():raise RuntimeError("Account authorization is required")
 if credential.stat().st_mode & 0o077:raise RuntimeError("Credential file permissions must be 600")
 token=json.loads(credential.read_text())["huggingface"]
 api=HfApi(token=token)
 assert api.whoami()["name"]=="jklrc"
 log("HF_ACCOUNT_VERIFIED","jklrc")
 for repo_type,repo in REPOS.items():
  api.create_repo(repo_id=repo,repo_type=repo_type,private=False,exist_ok=True)
  info=api.repo_info(repo,repo_type=repo_type)
  assert not info.private
 con=sqlite3.connect(ROOT/"inventory.sqlite3");con.row_factory=sqlite3.Row
 assert (ROOT/"summary.json").is_file()
 # Publish cards and restoration metadata before the large objects.
 for kind,repo in REPOS.items():
  card=ROOT/("DATASET_CARD.md" if kind=="dataset" else "MODEL_CARD.md")
  api.upload_file(path_or_fileobj=str(card),path_in_repo="README.md",repo_id=repo,repo_type=kind,commit_message="Document OpenVLA experiment archive")
 for row in con.execute("SELECT * FROM shards ORDER BY repo,name").fetchall():
  name=row["name"];kind=row["repo"];repo=REPOS[kind]
  receipt=ROOT/"receipts"/(name+".json")
  if receipt.exists():
   previous=json.loads(receipt.read_text())
   if previous.get("verified") and previous["repo"]==repo:
    log("ALREADY_VERIFIED",name);continue
  log("BUILD",name)
  subprocess.run(["/root/autodl-tmp/vla-project/envs/openvla/bin/python","-B",str(ROOT/"archive.py"),"build",name],check=True)
  row=con.execute("SELECT * FROM shards WHERE name=?",(name,)).fetchone()
  shard=ROOT/"staging"/name
  for attempt in range(3):
   try:
    started=time.monotonic()
    result=api.upload_file(path_or_fileobj=str(shard),path_in_repo="shards/"+name,repo_id=repo,repo_type=kind,commit_message="Archive "+name)
    sha=getattr(result,"oid",None)
    if not sha:sha=api.repo_info(repo,repo_type=kind).sha
    log("UPLOADED",name,sha,"MiB/s",round(shard.stat().st_size/1024**2/(time.monotonic()-started),2))
    info=api.get_paths_info(repo,["shards/"+name],repo_type=kind,revision=sha)
    assert len(info)==1
    remote=info[0]
    assert remote.lfs is not None
    assert remote.size==row["size"] and remote.lfs.size==row["size"]
    assert remote.lfs.sha256==row["sha256"]
    size=remote.size
    count=row["files"]
    receipt.parent.mkdir(exist_ok=True)
    save(receipt,{"repo":repo,"repo_type":kind,"shard":name,"commit":sha,"size":size,"sha256":row["sha256"],"verified":True,"objects":count,"verification_method":"platform_lfs_size_sha256","objects_checked_after_download":False})
    temporary=ROOT/"staging"/(name+".verify")
    temporary.unlink(missing_ok=True)
    shard.unlink()
    con.execute("UPDATE shards SET status='metadata_verified' WHERE name=?",(name,));con.commit()
    log("PLATFORM_SIZE_SHA256_VERIFIED",name,size)
    break
   except Exception as exc:
    log("RETRY",name,attempt+1,type(exc).__name__)
    if attempt==2:raise
    time.sleep(10*(attempt+1))
 subprocess.run(["/root/autodl-tmp/vla-project/envs/openvla/bin/python","-B",str(ROOT/"archive.py"),"export"],check=True)
 for kind,repo in REPOS.items():
  for path in sorted((ROOT/"manifests").iterdir()):
   api.upload_file(path_or_fileobj=str(path),path_in_repo="manifests/"+path.name,repo_id=repo,repo_type=kind,commit_message="Publish verified restoration manifest")
  for filename in ("summary.json","checkpoints.json","episode-collections.json"):
   api.upload_file(path_or_fileobj=str(ROOT/filename),path_in_repo="manifests/"+filename,repo_id=repo,repo_type=kind,commit_message="Publish archive index")
 save(ROOT/"upload-complete.json",{"verified":True,"verification_mode":"platform_size_sha256_without_full_redownload","repos":REPOS,"shards":con.execute("SELECT COUNT(*) FROM shards WHERE status IN ('verified','metadata_verified')").fetchone()[0]})
 log("ALL_SHARDS_VERIFIED")

if __name__=="__main__":run()

