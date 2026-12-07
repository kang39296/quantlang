"""Download pinned public research assets to an isolated directory before GPU allocation."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
import requests

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REV = "cdbee75f17c01a7cc42f958dc650907174af0554"
DATA = "facebook/belebele"
DATA_REV = "c8e56b6fb6e58e7000e648ffb8828375ac7c059b"
LANG = dict(en="eng_Latn", ko="kor_Hang", vi="vie_Latn", zh="zho_Hans", es="spa_Latn")


def fetch(task):
    url, path, size, sha = task
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        tmp = path.with_suffix(path.suffix + ".partial")
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--connect-timeout", "12",
                        "--max-time", "1800", "-C", "-", "-o", str(tmp), url], check=True)
        tmp.replace(path)
    if size and path.stat().st_size != size:
        raise ValueError(f"Wrong file size: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    if sha and digest.hexdigest() != sha:
        raise ValueError(f"Wrong SHA256: {path}")
    print(f"Verified {path}", flush=True)
    return str(path), digest.hexdigest()


def main():
    resp = requests.get(f"https://huggingface.co/api/models/{MODEL}/revision/{REV}?blobs=true",timeout=30)
    resp.raise_for_status()
    files = resp.json()["siblings"]
    tasks = [(f"https://huggingface.co/{MODEL}/resolve/{REV}/{f['rfilename']}",
              Path("model")/f["rfilename"], f.get("size"), f.get("lfs",{}).get("sha256"))
             for f in files if f["rfilename"].endswith((".json",".txt",".safetensors"))]
    for code in LANG.values():
        tasks.insert(0,(f"https://huggingface.co/datasets/{DATA}/resolve/{DATA_REV}/data/{code}.jsonl",
                        Path("data") / (code+".jsonl"), None, None))
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        checked = dict(pool.map(fetch,tasks))
    Path("assets.json").write_text(json.dumps(checked,sort_keys=True,indent=2))

if __name__ == "__main__":
    main()
