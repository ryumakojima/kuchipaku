"""Colabのセルから: import requests; exec(requests.get("https://raw.githubusercontent.com/ryumakojima/kuchipaku/main/colab/start.py").text)
kaggle.py を裏で動かし、終わったらGPUを返す。画面との接続が切れても中では続く。様子は /tmp/kuchi/log.txt"""
import os, subprocess, time
from google.colab import userdata, runtime
G, W = "https://github.com/ryumakojima/kuchipaku", "/tmp/kuchi"; os.makedirs(W, exist_ok=True); LOG = f"{W}/log.txt"
busy = lambda: subprocess.run(["pgrep", "-f", f"{W}/go.py"], capture_output=True).returncode == 0
if not busy():                                     # もう動いているときは、様子を見るだけ
    subprocess.run(f"rm -rf {W}/repo && git clone -q --depth 1 {G} {W}/repo", shell=True, check=True)
    F = {n: open(f"{W}/repo/colab/{n}", encoding="utf-8").read() for n in ("collect.py", "kuchipaku.py", "titles.json")}
    open(f"{W}/go.py", "w", encoding="utf-8").write(open(f"{W}/repo/colab/kaggle.py", encoding="utf-8").read().replace("__FILES__", repr(F), 1))
    env = {**os.environ, "KAGGLE_API_TOKEN": userdata.get("KAGGLE_API_TOKEN"), "CUT_HOURS": "3.5", "TRAIN_HOURS": "2.5", "PYTHONUNBUFFERED": "1"}
    subprocess.Popen(["python3", f"{W}/go.py"], env=env, stdout=open(LOG, "a"), stderr=subprocess.STDOUT, start_new_session=True)
    print("動かしました")
at = os.path.getsize(LOG) if os.path.exists(LOG) else 0
while busy():
    time.sleep(30)
    with open(LOG, "rb") as f: f.seek(at); t = f.read()
    at += len(t); print(t.decode("utf-8", "replace"), end="", flush=True)
t = open(LOG, encoding="utf-8", errors="replace").read(); print("終わり", t[-1500:])
if "全部おわり" in t: runtime.unassign()
