"""ColabのGPUで、大型モデル（colab/big.py）を学習する。口元の映像は、Kaggle（colab/mouth.py）が作ったものを使う
40分ごとに、一番よいモデルを自分用のKaggleデータ kuchipaku-models（非公開）に置く。切れても、もう一度動かせば続きから。口元の映像は置かない"""
import json, os, shutil, subprocess, sys, threading, time
from google.colab import userdata
R = "/content/repo"; U = "/content/upbig"; M = "/content/mouth"; O = "/content/big"; ME = "ryumakojima"
os.environ.update(KAGGLE_API_TOKEN=userdata.get("KAGGLE_API_TOKEN"), PYTHONUNBUFFERED="1"); os.environ.setdefault("TRAIN_HOURS", "5"); os.environ.setdefault("FRAMES", "1000")
for d in (U, M, O): os.makedirs(d, exist_ok=True)
sh = lambda c: subprocess.run(c, shell=True).returncode; sh("pip install -q kaggle==2.2.6")
if not os.path.exists(f"{M}/mouth.pt"): sh(f"kaggle kernels output {ME}/kuchipaku-mouth -p {M} --file-pattern '^mouth[.]pt$' > /tmp/m.txt 2>&1")
if not os.path.exists(f"{M}/mouth.pt"):                      # Kaggleでまだできていなければ、ここで作る
    I = "/content/in2"; C = f"{R}/colab"; rd = lambda n: open(f"{C}/{n}", encoding="utf-8").read(); print("口元の映像を、ここで作ります。CPU", os.cpu_count(), flush=True)
    for k, fs in {"choose": ["talk.pt"], "n": ["long.pt"], "e": ["crops.bin"], **{f"talk{i}": ["takes.bin"] for i in range(4)}}.items():
        os.makedirs(f"{I}/{k}", exist_ok=True)
        for f in fs:
            if not os.path.exists(f"{I}/{k}/{f}"): sh(f"kaggle kernels output {ME}/kuchipaku-{k} -p {I}/{k} --file-pattern '^{f.replace('.', '[.]')}$' > /tmp/m.txt 2>&1")
            assert os.path.exists(f"{I}/{k}/{f}"), f"{k} の {f} を持ってこられません " + open("/tmp/m.txt").read()[-300:]
        print("  受け取り", k, flush=True)
    open("/tmp/mouth.py", "w", encoding="utf-8").write(rd("mouth.py").replace("__FILES__", repr({"kuchipaku.py": rd("kuchipaku.py"), "longlib.py": rd("long.py").replace("__FILES__", "{}", 1)}), 1))
    q = subprocess.Popen([sys.executable, "-u", "/tmp/mouth.py"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, "INPUT": I, "OUT": M, "KUCHI": "/tmp/kuchi_big", "MULTIVSR": "/tmp/kuchi_big/multivsr"})
    for l in q.stdout:
        if l.startswith("[") or "rror" in l: print(l[:300].rstrip(), flush=True)
    assert q.wait() == 0, "口元の映像づくりが止まりました"
print("口元の映像", round(os.path.getsize(f"{M}/mouth.pt") / 2**30, 1), "GB", flush=True)
if not os.path.exists(f"{O}/big.pt"): sh(f"kaggle datasets download {ME}/kuchipaku-models -p {U} --unzip > /dev/null 2>&1")
RES = f"{U}/big.pt" if os.path.exists(f"{U}/big.pt") else ""; print("前回の続き" if RES else "はじめから", flush=True); LOCK = threading.Lock(); seen = [0]

def save(note):
    with LOCK:
        if os.path.exists(f"{O}/big.pt") and os.path.getmtime(f"{O}/big.pt") > seen[0]: seen[0] = os.path.getmtime(f"{O}/big.pt"); shutil.copy(f"{O}/big.pt", f"{U}/new.tmp"); os.replace(f"{U}/new.tmp", f"{U}/big.pt")
        elif note == "途中": return
        json.dump({"title": "kuchipaku-models", "id": f"{ME}/kuchipaku-models", "licenses": [{"name": "other"}]}, open(f"{U}/dataset-metadata.json", "w")); t = lambda: open("/tmp/upb.txt").read()
        if sh(f"kaggle datasets version -p {U} -m '{note}' > /tmp/upb.txt 2>&1") or "rror" in t(): sh(f"kaggle datasets create -p {U} > /tmp/upb.txt 2>&1")
        print("保存:", note, t().replace("\r", "\n")[-200:].strip(), flush=True)

open("/content/log.txt", "w").close(); shutil.copy("/content/log.txt", f"{U}/log.txt"); save("はじめ")      # 保存できることを、先に確かめる
def every():
    while True: time.sleep(2400); shutil.copy("/content/log.txt", f"{U}/log.txt"); save("途中")
threading.Thread(target=every, daemon=True).start()
open("/tmp/big.py", "w", encoding="utf-8").write(open(f"{R}/colab/big.py", encoding="utf-8").read().replace("__FILES__", "{}", 1))
p = subprocess.Popen([sys.executable, "-u", "/tmp/big.py"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, "INPUT": M, "OUT": O, "RESUME": RES})
with open("/content/log.txt", "a", encoding="utf-8") as f:
    for l in p.stdout:
        if "WARN" not in l: print(l[:300].rstrip(), flush=True); f.write(l); f.flush()
assert p.wait() == 0, "学習が止まりました"
shutil.copy("/content/log.txt", f"{U}/log.txt"); save("大型モデルの学習"); print("大型モデルはここまで", flush=True)
