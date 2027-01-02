"""zunda.py が作った口元の映像（©SSS）を、本人だけが見られるKaggleの非公開データ kuchipaku-zunda に置く。本人の許可をもらってから動かす"""
import json, os, subprocess
from google.colab import runtime, userdata
os.environ["KAGGLE_API_TOKEN"] = userdata.get("KAGGLE_API_TOKEN"); O = "/content/zout"; sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True)
assert os.path.getsize(f"{O}/mouth.pt") > 1e8; [os.remove(f"{O}/{f}") for f in os.listdir(O) if f != "mouth.pt"]; sh("pip install -q kaggle==2.2.6")
json.dump({"title": "kuchipaku-zunda", "id": "ryumakojima/kuchipaku-zunda", "licenses": [{"name": "other"}]}, open(f"{O}/dataset-metadata.json", "w"))
r = sh(f"kaggle datasets create -p {O}"); t = (r.stdout + r.stderr).strip()[-400:]; print(t)      # create は --public を付けないかぎり非公開
if "rror" in t or r.returncode: r = sh(f"kaggle datasets version -p {O} -m update"); print((r.stdout + r.stderr).strip()[-400:])
