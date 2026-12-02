"""Record current content hashes without retaining obsolete source snapshots."""
import hashlib
import subprocess
import time

from quantlang import ROOT
from quantlang.io import atomic_json

paths=[]
for pattern in ["src/**/*.py", "scripts/*", "tests/*.py", "configs/*", "requirements*.txt", "pyproject.toml", "README.md"]:
    paths.extend(p for p in ROOT.glob(pattern) if p.is_file())
head=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True)
working=subprocess.run(['git','status','--porcelain'],cwd=ROOT,capture_output=True,text=True)
record={"created_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
        "git_head":head.stdout.strip() if head.returncode==0 else None,
        "git_worktree_dirty":bool(working.stdout.strip()) if working.returncode==0 else None,
        "files":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(paths))}}
latest=ROOT/"manifests/source-hashes.json"
atomic_json(latest,record)
print(len(record["files"]),"source/config hashes saved")
