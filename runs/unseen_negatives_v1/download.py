import json
from huggingface_hub import snapshot_download
sel = json.load(open("runs/unseen_negatives_v1/selection.json"))
for m in sel["models"]:
    p = snapshot_download(m["hf_id"], revision=m["revision"], local_dir=f"models/unseen/{m['name']}",
                          allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken", "tokenizer*"])
    print("downloaded", m["name"], p, flush=True)
