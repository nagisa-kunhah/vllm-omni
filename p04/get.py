import json
from huggingface_hub import snapshot_download
files=set(v for k,v in json.load(open("index.json"))["weight_map"].items() if k.startswith("llm."))
snapshot_download("openbmb/MiniCPM-o-5_5", revision="360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be",local_dir="/workspace/model",allow_patterns=[*files,"*.json","*.txt","*.model","*.jinja","*.py"], max_workers=6)
