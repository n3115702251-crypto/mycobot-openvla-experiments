import os,time,json,sqlite3,subprocess,hashlib,shutil,zipfile,gzip,re
from pathlib import Path
import xml.etree.ElementTree as ET
from huggingface_hub import HfApi
ROOT=Path("/root/autodl-tmp/vla-archive-20261128")
PROJECT=Path("/root/autodl-tmp/vla-project").resolve()
PY="/root/autodl-tmp/vla-project/envs/openvla/bin/python"
def log(*a):print(time.strftime("%Y-%m-%d %H:%M:%S"),*a,flush=True)
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n")
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(4*1024**2),b""):h.update(b)
 return h.hexdigest()
def publish():
 subprocess.run([PY,str(ROOT/"launch-github.py")],check=True)
def copy_evidence():
 dest=ROOT/"github"/"archive";dest.mkdir(exist_ok=True)
 for name in ["summary.json","cleanup-plan-summary.json","image-decoding-verified.json","upload-complete.json","archive-complete.json","cleanup-result.json","restore-smoke-test.json","platform-metadata-verification.json","retained-environment-verification.json"]:
  p=ROOT/name
  if p.is_file():shutil.copyfile(p,dest/name)
 for name in ["cleanup-plan.jsonl","cleanup-receipts.jsonl"]:
  p=ROOT/name
  if p.is_file():
   with p.open("rb") as src,gzip.open(dest/(name+".gz"),"wb") as dst:shutil.copyfileobj(src,dst)
 rec=dest/"receipts";rec.mkdir(exist_ok=True)
 for p in (ROOT/"receipts").glob("*.json"):shutil.copyfile(p,rec/p.name)
 for name in ["prepare-cleanup.py","finalize-archive.py","archive.py","launch-upload.py","direct-upload.py","extend-cleanup.py","status.py","verify-platform-metadata.py"]:
  shutil.copyfile(ROOT/name,dest/name)
 docs=ROOT/"github"/"docs";docs.mkdir(exist_ok=True)
 shutil.copyfile(ROOT/"experiment-report.docx",docs/"OpenVLA-experiment-report.docx")
def run():
 log("WAITING_FOR_ALL_UPLOAD_VERIFICATIONS")
 while not (ROOT/"upload-complete.json").is_file():
  if (ROOT/"upload-terminal-failure.json").is_file():
   raise RuntimeError("Upload stopped after retries; original data preserved")
  time.sleep(15)
 while not (ROOT/"image-decoding-verified.json").is_file():
  time.sleep(15)
 while not (ROOT/"cleanup-plan-summary.json").is_file():time.sleep(5)
 db=sqlite3.connect(ROOT/"inventory.sqlite3");db.row_factory=sqlite3.Row
 rows=list(db.execute("SELECT * FROM shards"))
 assert len(rows)==65 and all(r["status"] in {"verified","metadata_verified"} for r in rows)
 for r in rows:
  receipt=json.loads((ROOT/"receipts"/(r["name"]+".json")).read_text())
  assert receipt["verified"] and receipt["sha256"]==r["sha256"] and receipt["size"]==r["size"] and receipt["objects"]==r["files"]
 selected={r["path"]:dict(r) for r in db.execute("SELECT path,size,sha256,repo,shard FROM files")}
 for r in db.execute("SELECT logical,physical FROM aliases"):
  assert r["physical"] in selected
  assert not Path(r["logical"]).is_absolute() and ".." not in Path(r["logical"]).parts
 checkpoints=json.loads((ROOT/"checkpoints.json").read_text())
 assert len(checkpoints)==41 and sum(bool(c["resume"]) for c in checkpoints)==3
 assert json.loads((ROOT/"image-decoding-verified.json").read_text())["full_pixel_decode"]
 proof_path=ROOT/"platform-metadata-verification.json"
 if proof_path.exists() and (ROOT/"archive-complete.json").exists():
  proof=json.loads(proof_path.read_text())
  assert proof["status"]=="PASS" and proof["shards"]==65 and proof["metadata_files"]==12 and not proof["full_archive_redownload"]
  versions=json.loads((ROOT/"archive-complete.json").read_text())["repositories"]
  expected_shards={(r["repo"],"shards/"+r["name"]):(r["size"],r["sha256"]) for r in rows}
  for item in proof["files"]:
   assert item["revision"]==versions[item["kind"]]["commit"]
   if item["is_shard"]:
    assert expected_shards[(item["kind"],item["path"])]==(item["size"],item["sha256"])
   else:
    name=Path(item["path"]).name
    assert name in {"files.jsonl","aliases.jsonl","shards.json","summary.json","checkpoints.json","episode-collections.json"}
    local=ROOT/"manifests"/name if name in {"files.jsonl","aliases.jsonl","shards.json"} else ROOT/name
    assert local.stat().st_size==item["size"] and sha(local)==item["sha256"]
  log("REUSING_VERIFIED_PLATFORM_RECORDS")
 else:
  credentials=json.loads((ROOT/"credentials.json").read_text())
  api=HfApi(token=credentials["huggingface"])
  assert api.whoami()["name"]=="jklrc"
  repos={"dataset":"jklrc/mycobot-openvla-experiments","model":"jklrc/mycobot-openvla-adapters"}
  versions={}
  for kind,repo in repos.items():
   for p in [ROOT/"image-decoding-verified.json",ROOT/"cleanup-plan-summary.json"]:
    api.upload_file(path_or_fileobj=str(p),path_in_repo="verification/"+p.name,repo_id=repo,repo_type=kind,commit_message="Record size and SHA-256 archive verification")
   for p in sorted((ROOT/"receipts").glob(kind+"-*.json")):
    api.upload_file(path_or_fileobj=str(p),path_in_repo="verification/receipts/"+p.name,repo_id=repo,repo_type=kind,commit_message="Record verified shard "+p.stem)
   versions[kind]={"repo":repo,"commit":api.repo_info(repo,repo_type=kind).sha}
  dump(ROOT/"archive-complete.json",{"status":"ARCHIVE_VERIFIED_BEFORE_CLEANUP","shards":65,"adapters":41,"resume_states":3,"verification_mode":"official_platform_file_size_and_LFS_SHA256","repositories":versions})
  subprocess.run([PY,str(ROOT/"verify-platform-metadata.py")],check=True)
 guide=(ROOT/"RESTORE.template.md").read_text().replace("@DATASET_REVISION@",versions["dataset"]["commit"]).replace("@MODEL_REVISION@",versions["model"]["commit"])
 assert "@DATASET_REVISION@" not in guide and "@MODEL_REVISION@" not in guide
 (ROOT/"github/RESTORE.md").write_text(guide)
 copy_evidence();publish()
 log("PUBLIC_MANIFESTS_AND_VERIFICATION_PUBLISHED")
 if (ROOT/"STOP_BEFORE_CLEANUP").exists():raise RuntimeError("Cleanup explicitly stopped; originals preserved")
 plan=[json.loads(line) for line in (ROOT/"cleanup-plan.jsonl").read_text().splitlines()]
 # Preflight every target before deleting any file.
 for preflight_index,item in enumerate(plan,1):
  if preflight_index%5000==0:log("CLEANUP_PREFLIGHT_CHECKED",preflight_index,len(plan))
  rel=Path(item["path"]);p=PROJECT/rel
  assert not rel.is_absolute() and ".." not in rel.parts and p.resolve().is_relative_to(PROJECT)
  assert not p.is_symlink() and p.is_file()
  st=p.stat();assert st.st_size==item["size"] and st.st_mtime_ns==item["mtime_ns"]
  reason=item["reason"]
  if reason=="verified_archive_original":
   a=item["archive"];assert item["path"] in selected and a["shard"] in {r["name"] for r in rows}
   assert rel.parts[0] in {"data","runs","checks"} and sha(p)==a["sha256"]
  elif reason=="rebuildable_rlds":
   assert rel.parts[0]=="data" and "rlds" in rel.parts
  elif reason=="nonselected_training_state":
   assert rel.parts[0]=="runs" and p.name in {"optimizer.pt","random-state.pt"}
  elif reason=="installed_package_download":
   assert rel.parts[:2]==("materials","installers") and p.suffix.lower() in {".zip",".deb",".exe",".tar",".gz"}
  elif reason=="unretained_one_step_probe":
   assert rel.parts[:3]==("checks","front-high-multi-start","gpu-probe") and p.name in {"adapter_model.safetensors","optimizer.pt","tokenizer.model"}
  elif reason=="rebuildable_render_cache":
   assert rel.parts[0]=="checks" and "cache" in rel.parts
  elif reason=="rebuildable_smoke_rlds":
   assert rel.parts[0]=="checks" and "rlds" in rel.parts and ".tfrecord" in p.name
  else:raise RuntimeError("Unknown cleanup reason")
 log("CLEANUP_PREFLIGHT_PASSED",len(plan))
 before=shutil.disk_usage(PROJECT).free
 deleted=set();count=0;bytes_deleted=0
 receipt_path=ROOT/"cleanup-receipts.jsonl"
 with receipt_path.open("w") as out:
  for item in plan:
   p=PROJECT/item["path"];st=p.stat()
   assert st.st_size==item["size"] and st.st_mtime_ns==item["mtime_ns"] and not p.is_symlink() and p.resolve()==p
   p.unlink()
   deleted.add(item["path"]);count+=1;bytes_deleted+=item["size"]
   out.write(json.dumps({"path":item["path"],"size":item["size"],"reason":item["reason"]})+"\n")
   if count%2000==0:out.flush();log("CLEANED_FILES",count)
  for row in db.execute("SELECT logical,physical FROM aliases"):
   if row["physical"] not in deleted:continue
   p=PROJECT/row["logical"]
   if p.is_symlink() and p.resolve(strict=False)==PROJECT/row["physical"]:
    p.unlink()
 out=None
 for dirname in ["data","runs","checks"]:
  for current,dirs,files in os.walk(PROJECT/dirname,topdown=False,followlinks=False):
   p=Path(current)
   if p==PROJECT/dirname:continue
   try:p.rmdir()
   except OSError:pass
 after=shutil.disk_usage(PROJECT).free
 result={"status":"COMPLETE","deleted_files":count,"logical_bytes_removed":bytes_deleted,"free_bytes_before":before,"free_bytes_after":after,"actual_freed_bytes":after-before,"retained":["Isaac Sim","OpenVLA Python environment","OpenVLA-7B","robot assets","source and configuration","small metrics and logs","unarchived evidence"]}
 dump(ROOT/"cleanup-result.json",result)
 copy_evidence()
 publish()
 dump(ROOT/"finished.json",{"status":"DATA_ARCHIVE_AND_CLEANUP_COMPLETE_REPORT_PENDING","report":"Final report publication pending primary-agent review","cleanup":result,"repositories":versions,"github":json.loads((ROOT/"github-published.json").read_text())})
 log("CREDENTIAL_REMOVAL_PENDING_FINAL_REPORT_PUBLICATION")
 log("ARCHIVE_AND_CLEANUP_COMPLETE",json.dumps(result))
if __name__=="__main__":
 try:run()
 except Exception as e:
  log("STOPPED",type(e).__name__,str(e))
  raise

