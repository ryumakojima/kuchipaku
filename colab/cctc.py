"""ColabのGPUで、口の形からかなを読む学習（colab/ctc.py）を動かす。口元の映像はKaggleの kuchipaku-mouth のもの
モデルと記録は、自分用のKaggleデータ kuchipaku-ctc（非公開）に置く。口元の映像は置かない。終わったら（止まっても）GPUを切る"""
import json, os, shutil, subprocess, sys, time
from google.colab import runtime, userdata
R = "/content/repo/colab"; M = "/content/mouth"; O = "/content/ctc"; U = "/content/upctc"; ME = "ryumakojima"; ID = f"{ME}/kuchipaku-ctc"
os.environ.update(KAGGLE_API_TOKEN=userdata.get("KAGGLE_API_TOKEN"), PYTHONUNBUFFERED="1")
for a, b in {"TRAIN_HOURS": "3", "FRAMES": "1500", "LR": "5e-5", "EVERY": "500", "PATIENCE": "8"}.items(): os.environ.setdefault(a, b)
for d in (M, O, U): os.makedirs(d, exist_ok=True)
sh = lambda c: subprocess.run(c, shell=True).returncode; rd = lambda n: open(f"{R}/{n}", encoding="utf-8").read(); tail = lambda f: open(f).read().replace("\r", "\n")[-250:].strip()

def save():
    shutil.copy("/content/log_ctc.txt", U); json.dump({"title": "kuchipaku-ctc", "id": ID, "licenses": [{"name": "other"}]}, open(f"{U}/dataset-metadata.json", "w"))
    if os.path.exists(f"{O}/ctc.pt"): shutil.copy(f"{O}/ctc.pt", U)
    if sh(f"kaggle datasets version -p {U} -m '記録' > /tmp/u.txt 2>&1") or "rror" in tail("/tmp/u.txt"): sh(f"kaggle datasets create -p {U} > /tmp/u.txt 2>&1")
    print("保存:", tail("/tmp/u.txt"), flush=True)

try:
    sh("pip install -q kaggle==2.2.6")
    if not os.path.exists(f"{M}/mouth.pt"): sh(f"kaggle kernels output {ME}/kuchipaku-mouth -p {M} --file-pattern '^mouth[.]pt$' > /tmp/m.txt 2>&1")
    assert os.path.exists(f"{M}/mouth.pt"), "mouth.pt を持ってこられません " + tail("/tmp/m.txt")
    print("口元の映像", round(os.path.getsize(f"{M}/mouth.pt") / 2**30, 1), "GB", flush=True)
    open("/tmp/ctc.py", "w", encoding="utf-8").write(rd("ctc.py").replace("__FILES__", repr({"big.py": rd("big.py")}), 1))
    p = subprocess.Popen([sys.executable, "-u", "/tmp/ctc.py"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, "INPUT": M, "OUT": O})
    with open("/content/log_ctc.txt", "w", encoding="utf-8") as f:
        for l in p.stdout:
            f.write(l); f.flush()
            if not any(x in l for x in ("WARN", "malicious", "A new version", "oneDNN", "port.cc")) and not l.startswith("- "): print(l[:300].rstrip(), flush=True)
    print("おわり" if p.wait() == 0 else "途中で止まりました", flush=True); save()
finally:
    print("GPUを切ります", flush=True); time.sleep(20); runtime.unassign()
