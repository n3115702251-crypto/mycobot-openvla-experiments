from pathlib import Path
import os,time,subprocess,sys
pid=18871
while Path(f'/proc/{pid}/cmdline').is_file():
 try: cmd=Path(f'/proc/{pid}/cmdline').read_bytes()
 except FileNotFoundError: break
 if b'advanced-pilot/everyday/run.py' not in cmd: break
 time.sleep(2)
subprocess.run([sys.executable,'-u',sys.argv[1]],check=True)
