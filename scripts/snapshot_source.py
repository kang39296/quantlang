"""Record content hashes when this workspace has no writable/valid Git repository."""
import hashlib
import time

from quantlang import ROOT
from quantlang.io import atomic_json,digest,load_json

paths=[]
for pattern in ["src/**/*.py", "scripts/*", "tests/*.py", "configs/*", "requirements*.txt", "pyproject.toml",
                "README.md","DECISIONS.md","RUNS.md","LIMITATIONS.md","ANALYSIS_PLAN.md","paper/*.md","paper/*.bib"]:
    paths.extend(p for p in ROOT.glob(pattern) if p.is_file())
record={"created_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
        "git_status":"Workspace .git is read-only and has no valid HEAD; content hashes supplied instead",
        "files":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(paths))}}
latest=ROOT/"manifests/source-hashes.json"
history=ROOT/"manifests/source-history"
if latest.exists():
    old=load_json(latest)
    atomic_json(history/(digest(old)+".json"),old)
atomic_json(history/(digest(record)+".json"),record)
atomic_json(latest,record)
print(len(record["files"]),"source/config hashes saved")
