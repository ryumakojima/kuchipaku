"""日本語専用の公開モデル（Japanese AV-HuBERT / AVista）の中身と使い方を見る"""
import subprocess, sys, os, json
FILES = __FILES__
subprocess.run(f"{sys.executable} -m pip install -q -U huggingface_hub", shell=True)
from huggingface_hub import HfApi, hf_hub_download
api = HfApi()
for r in ("enactic/avista-base", "enactic/avista-large", "enactic/japanese-avhubert-base", "enactic/japanese-avhubert-large"):
    try:
        i = api.model_info(r, files_metadata=True); print("=====", r, i.card_data.get("license") if i.card_data else None, i.gated, [(f.rfilename, (f.size or 0) // 2**20) for f in i.siblings], flush=True)
    except Exception as e: print("=====", r, repr(e)[:200])
for r, fs in (("enactic/avista-base", ("README.md", "config.json", "preprocessor_config.json", "tokenizer_config.json")), ("enactic/japanese-avhubert-base", ("README.md", "config.json"))):
    for f in fs:
        try: print(f"##### {r}/{f}\n" + open(hf_hub_download(r, f), encoding="utf-8").read()[:6500], flush=True)
        except Exception as e: print(r, f, repr(e)[:120])
for f in [f.rfilename for f in api.model_info("enactic/avista-base").siblings if f.rfilename.endswith(".py")]:
    t = open(hf_hub_download("enactic/avista-base", f), encoding="utf-8").read(); print(f"##### {f} {len(t)}\n" + (t[:12000] if "feature" in f or "process" in f or "config" in f else "\n".join(l for l in t.split("\n") if l.lstrip().startswith(("def ", "class ")))[:5000]), flush=True)
