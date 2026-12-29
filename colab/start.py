"""Colabのセルから: import requests; exec(requests.get("https://raw.githubusercontent.com/ryumakojima/kuchipaku/main/colab/start.py").text)
kaggle.py を裏で動かし、終わったらGPUを返す。画面との接続が切れても中では続く。様子は /tmp/kuchi/log.txt"""
import glob, os, subprocess, time
from google.colab import userdata, runtime
G, W = "https://github.com/ryumakojima/kuchipaku", "/tmp/kuchi"; os.makedirs(W, exist_ok=True); LOG = f"{W}/log.txt"
busy = lambda: subprocess.run(["pgrep", "-f", f"{W}/go.py"], capture_output=True).returncode == 0
JOB = globals().get("JOB", {})                     # 例: JOB = {"TITLES": "titles2.json", "MERGE": "ryumakojima/kuchipaku-k", "CUT_HOURS": "2.8"}
if JOB.get("SH"):                                  # 短い仕事を1つだけ動かす（例: back.sh）
    subprocess.run(f"git -C {W}/repo pull -q", shell=True); print(subprocess.run(["bash", f"{W}/repo/colab/{JOB['SH']}"], env={**os.environ, "KAGGLE_API_TOKEN": userdata.get("KAGGLE_API_TOKEN")}, capture_output=True, text=True).stdout)
elif not busy():                                   # もう動いているときは、様子を見るだけ
    subprocess.run(f"cd {W} && rm -rf data in inbox shard* work* config*.json; [ -f log.txt ] && mv log.txt log_$(date +%H%M).txt", shell=True)      # 前の仕事の残りを片付ける（自分の動画 mine_* は残す）
    subprocess.run(f"rm -rf {W}/repo && git clone -q --depth 1 {G} {W}/repo", shell=True, check=True)
    if JOB.get("LONG"): subprocess.run(f"cp {W}/repo/colab/now.py {W}/go.py", shell=True, check=True)      # 長い場面で学習する
    elif JOB.get("GO"): subprocess.run(f"cp {W}/repo/colab/{JOB['GO']} {W}/go.py", shell=True, check=True)      # 決まった仕事を動かす（例: four.py）
    else:
        F = {n: open(f"{W}/repo/colab/{JOB.get('TITLES', n) if n == 'titles.json' else n}", encoding="utf-8").read() for n in ("collect.py", "kuchipaku.py", "titles.json", "more.py", "pick.py")}
        open(f"{W}/go.py", "w", encoding="utf-8").write(open(f"{W}/repo/colab/kaggle.py", encoding="utf-8").read().replace("__FILES__", repr(F), 1))
    env = {**os.environ, "KAGGLE_API_TOKEN": userdata.get("KAGGLE_API_TOKEN"), "CUT_HOURS": "3.5", "TRAIN_HOURS": "2.5", "PYTHONUNBUFFERED": "1", **JOB}
    subprocess.Popen(["python3", f"{W}/go.py"], env=env, stdout=open(LOG, "a"), stderr=subprocess.STDOUT, start_new_session=True)
    print("動かしました")
    if glob.glob(f"{W}/mine_*/own.json"):          # 自分の動画があれば、そのあと自分の口の学習もする
        subprocess.run(f"cp {W}/repo/colab/own_train.py {W}/repo/colab/after.sh {W}/", shell=True); subprocess.Popen(["bash", f"{W}/after.sh", f"{W}/go.py"], start_new_session=True)
at = os.path.getsize(LOG) if os.path.exists(LOG) else 0
stop = lambda: JOB.get("KEEP") and not os.path.exists(f"{W}/stop") and time.time() - T0 < 4 * 3600      # KEEP = 終わっても、GPUを返さず待つ（/tmp/kuchi/stop を作ると返す）
T0 = time.time()
while busy() or stop():
    time.sleep(30)
    with open(LOG, "rb") as f: f.seek(at); t = f.read()
    at += len(t); print(t.decode("utf-8", "replace"), end="", flush=True)
t = open(LOG, encoding="utf-8", errors="replace").read(); print("終わり", t[-1500:])
if ("Kaggleに戻しました" if JOB.get("LONG") else "全部おわり") in t: runtime.unassign()      # 結果を戻せたときだけ、GPUを返す
