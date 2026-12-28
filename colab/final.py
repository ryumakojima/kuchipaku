"""Colabのセルから: 直したやり方で本番の学習をして、Kaggleの自分用データに戻し、GPUを返す"""
import os, subprocess
from google.colab import runtime, userdata
W = "/tmp/kuchi"; os.environ.update(KAGGLE_API_TOKEN=userdata.get("KAGGLE_API_TOKEN"), MULTIVSR=f"{W}/multivsr", PYTHONUNBUFFERED="1")
subprocess.run(f"rm -rf {W}/repo && git clone -q --depth 1 https://github.com/ryumakojima/kuchipaku {W}/repo && cp {W}/repo/colab/*.py {W}/", shell=True, check=True)
p = subprocess.Popen(["python3", f"{W}/final_run.py"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
with open(f"{W}/final.txt", "a") as f:
    for l in p.stdout: print(l, end="", flush=True); f.write(l); f.flush()
if p.wait() == 0: runtime.unassign()
