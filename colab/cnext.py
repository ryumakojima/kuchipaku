"""Colabで、大型モデルの続きの学習（colab/cbig.py → big.py）。2回目に増やした普段の話（Kaggleの kuchipaku-mouth2）も足す。終わったら（止まっても）GPUを切る"""
import os, subprocess, time
from google.colab import runtime, userdata
os.environ.update(KAGGLE_API_TOKEN=userdata.get("KAGGLE_API_TOKEN")); os.environ.setdefault("TRAIN_HOURS", "3.3"); os.environ.pop("ONLY_TEST", None)
try:
    T = "/content/mouth/two"; os.makedirs(T, exist_ok=True); subprocess.run("pip install -q kaggle==2.2.6", shell=True)
    if not os.path.exists(f"{T}/mouth.pt"): subprocess.run(f"kaggle kernels output ryumakojima/kuchipaku-mouth2 -p {T} --file-pattern '^mouth[.]pt$' > /tmp/m2.txt 2>&1", shell=True)
    assert os.path.exists(f"{T}/mouth.pt"), "2回目の口元の映像がありません " + open("/tmp/m2.txt").read()[-300:]
    print("2回目の口元の映像", round(os.path.getsize(f"{T}/mouth.pt") / 2**30, 1), "GB", flush=True)
    exec(compile(open("/content/repo/colab/cbig.py", encoding="utf-8").read(), "cbig", "exec"))
finally:
    print("GPUを切ります", flush=True); time.sleep(20); runtime.unassign()
