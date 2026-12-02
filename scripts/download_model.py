import quantlang
from quantlang import ROOT
from quantlang.io import load_json
from huggingface_hub import snapshot_download

model = "Qwen/Qwen2.5-3B-Instruct"
revision = load_json(ROOT / "manifests/access.json")["models"][model]["revision"]
print(snapshot_download(model, revision=revision,
      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "LICENSE", "README.md"],
      max_workers=2))
