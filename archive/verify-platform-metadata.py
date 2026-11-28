from pathlib import Path
import hashlib,json,time,sqlite3
from huggingface_hub import HfApi
ROOT=Path("/root/autodl-tmp/vla-archive-20261128")
def hashes(path):
 sha=hashlib.sha256();blob=hashlib.sha1()
 blob.update(b"blob "+str(path.stat().st_size).encode()+b"\0")
 with path.open("rb") as f:
  for data in iter(lambda:f.read(4*1024**2),b""):sha.update(data);blob.update(data)
 return sha.hexdigest(),blob.hexdigest()
def verify():
 pinned=json.loads((ROOT/"archive-complete.json").read_text())["repositories"]
 db=sqlite3.connect(ROOT/"inventory.sqlite3");db.row_factory=sqlite3.Row
 api=HfApi(token=False)
 evidence=[]
 metadata={"files.jsonl":ROOT/"manifests/files.jsonl","aliases.jsonl":ROOT/"manifests/aliases.jsonl","shards.json":ROOT/"manifests/shards.json","summary.json":ROOT/"summary.json","checkpoints.json":ROOT/"checkpoints.json","episode-collections.json":ROOT/"episode-collections.json"}
 for kind in ["dataset","model"]:
  repo=pinned[kind]["repo"];revision=pinned[kind]["commit"]
  assert not api.repo_info(repo,repo_type=kind,revision=revision).private
  rows=list(db.execute("SELECT * FROM shards WHERE repo=? ORDER BY name",(kind,)))
  expected={"shards/"+r["name"]:{"size":r["size"],"sha256":r["sha256"],"shard":True} for r in rows}
  for name,path in metadata.items():
   sha,blob=hashes(path);expected["manifests/"+name]={"size":path.stat().st_size,"sha256":sha,"git_blob_sha1":blob,"shard":False}
  actual=api.get_paths_info(repo,list(expected),repo_type=kind,revision=revision)
  assert {x.path for x in actual}==set(expected)
  for item in actual:
   ref=expected[item.path]
   assert item.size==ref["size"],"Remote size mismatch: "+item.path
   if item.lfs:
    assert item.lfs.size==ref["size"] and item.lfs.sha256==ref["sha256"],"Remote LFS SHA256 mismatch: "+item.path
   else:
    assert not ref["shard"] and item.blob_id==ref["git_blob_sha1"],"Remote git blob mismatch: "+item.path
   evidence.append({"repo":repo,"kind":kind,"revision":revision,"path":item.path,"size":item.size,"sha256":ref["sha256"],"is_shard":ref["shard"]})
  print(time.strftime("%Y-%m-%d %H:%M:%S"),"PUBLIC_PLATFORM_METADATA_VERIFIED",kind,len(rows),flush=True)
 assert sum(x["is_shard"] for x in evidence)==65
 result={"status":"PASS","method":"Official public platform file size and LFS SHA-256; git blob hash for small metadata","full_archive_redownload":False,"public_access":True,"shards":65,"metadata_files":12,"files":evidence,"time":time.strftime("%Y-%m-%d %H:%M:%S")}
 (ROOT/"platform-metadata-verification.json").write_text(json.dumps(result,indent=2))
 print("ALL_PUBLIC_PLATFORM_METADATA_MATCHES",flush=True)
if __name__=="__main__":verify()

