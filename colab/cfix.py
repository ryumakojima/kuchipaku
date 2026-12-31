"""Colabで、保存のときに壊れた2つのモデル（big.pt と ctc.pt）を直して、テストし直す。学習はしない。終わったらGPUを切る
直したモデルは、同じ自分用のKaggleデータ（非公開）に置き直す。口元の映像は置かない"""
import json, os, shutil, subprocess, sys, time
from google.colab import runtime, userdata
R = "/content/repo/colab"; M = "/content/mouth"; ME = "ryumakojima"; os.environ.update(KAGGLE_API_TOKEN=userdata.get("KAGGLE_API_TOKEN"), PYTHONUNBUFFERED="1", ONLY_TEST="1", FRAMES="1000")
sh = lambda c: subprocess.run(c, shell=True).returncode; rd = lambda n: open(f"{R}/{n}", encoding="utf-8").read(); tail = lambda f: open(f).read().replace("\r", "\n")[-250:].strip(); os.makedirs(M, exist_ok=True)
try:
    sh("pip install -q kaggle==2.2.6"); sh(f"kaggle kernels output {ME}/kuchipaku-mouth -p {M} --file-pattern '^mouth[.]pt$' > /tmp/m.txt 2>&1"); assert os.path.exists(f"{M}/mouth.pt"), tail("/tmp/m.txt")
    for name, data, code in (("ctc", "kuchipaku-ctc", rd("ctc.py").replace("__FILES__", repr({"big.py": rd("big.py")}), 1)), ("big", "kuchipaku-models", rd("big.py").replace("__FILES__", "{}", 1))):
        U = f"/content/{name}_u"; O = f"/content/{name}_o"; [os.makedirs(d, exist_ok=True) for d in (U, O)]; sh(f"kaggle datasets download {ME}/{data} -p {U} --unzip > /tmp/d.txt 2>&1"); print("==", name, os.listdir(U), flush=True)
        if not os.path.exists(f"{U}/{name}.pt"): print("モデルがありません", tail("/tmp/d.txt")); continue
        open(f"/tmp/{name}.py", "w", encoding="utf-8").write(code); p = subprocess.Popen([sys.executable, "-u", f"/tmp/{name}.py"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, "INPUT": M, "OUT": O, "RESUME": f"{U}/{name}.pt"})
        with open(f"{U}/log_fix.txt", "w", encoding="utf-8") as f:
            for l in p.stdout:
                f.write(l); f.flush()
                if l.startswith(("[", "普段", "会見", "学習した人", "Traceback")) or "Error" in l: print(l[:300].rstrip(), flush=True)
        if p.wait() == 0 and os.path.exists(f"{O}/{name}.pt"):
            shutil.copy(f"{O}/{name}.pt", U); json.dump({"title": data, "id": f"{ME}/{data}", "licenses": [{"name": "other"}]}, open(f"{U}/dataset-metadata.json", "w")); sh(f"kaggle datasets version -p {U} -m '直した' > /tmp/u.txt 2>&1"); print("保存:", tail("/tmp/u.txt"), flush=True)
finally:
    print("GPUを切ります", flush=True); time.sleep(20); runtime.unassign()
