"""ColabのGPUで、大型モデル（colab/mouth.py → colab/big.py）を学習する。colab/cdaily.py のあとに、同じ所で %run する
結果は、自分用のKaggleデータ kuchipaku-models（非公開）に置く。口元の映像は置かない"""
import glob, json, os, re, shutil, subprocess, sys, time
from google.colab import userdata
R = "/content/repo"; I = "/content/in"; U = "/content/upbig"; M = "/content/mouth"; ME = "ryumakojima"; C = f"{R}/colab"
os.environ.update(KAGGLE_API_TOKEN=userdata.get("KAGGLE_API_TOKEN"), REPO=R, KUCHI="/tmp/kuchi_big", MULTIVSR="/tmp/kuchi/multivsr", PYTHONUNBUFFERED="1"); os.environ.setdefault("TRAIN_HOURS", "5"); os.environ.setdefault("FRAMES", "1000")
for d in (U, M, f"{I}/choose", f"{I}/e", "/tmp/kuchi_big"): os.makedirs(d, exist_ok=True)
rd = lambda n: open(f"{C}/{n}", encoding="utf-8").read(); T = [f for f in ("/content/out/talk.pt", "/content/up/talk.pt") if os.path.exists(f)]; assert T, "先に cdaily.py を動かしてください"; shutil.copy(T[0], f"{I}/choose/talk.pt")

def run(name, files, **env):
    open(f"/tmp/{name}", "w", encoding="utf-8").write(rd(name).replace("__FILES__", repr(files), 1)); p = subprocess.Popen([sys.executable, "-u", f"/tmp/{name}"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, **env})
    with open(f"{U}/{name[:-3]}.txt", "w", encoding="utf-8") as f:
        for l in p.stdout:
            if "WARN" not in l: print(l[:300].rstrip(), flush=True); f.write(l); f.flush()
    assert p.wait() == 0, name + " が止まりました"

def save(note):
    json.dump({"title": "kuchipaku-models", "id": f"{ME}/kuchipaku-models", "licenses": [{"name": "other"}]}, open(f"{U}/dataset-metadata.json", "w"))
    if subprocess.run(f"kaggle datasets version -p {U} -m '{note}' > /tmp/upb.txt 2>&1", shell=True).returncode or "rror" in open("/tmp/upb.txt").read(): subprocess.run(f"kaggle datasets create -p {U} > /tmp/upb.txt 2>&1", shell=True)
    print("保存:", note, open("/tmp/upb.txt").read().replace("\r", "\n")[-300:].strip(), flush=True)

for f in ("/content/out/daily.pt", "/content/up/hear.bin", T[0]):      # 1つ目の学習の結果を、先に置いておく（cdaily.py の保存は、名前の重なりで失敗していた）
    if os.path.exists(f): shutil.copy(f, U)
save("会見を減らした学習")
if not os.path.exists(f"{M}/mouth.pt"):
    if not os.path.exists(f"{I}/e/crops.bin"): subprocess.run(f"kaggle kernels output {ME}/kuchipaku-e -p {I}/e --file-pattern '^crops[.]bin$' > /dev/null 2>&1", shell=True)
    assert os.path.exists(f"{I}/e/crops.bin"), "会見の顔の映像（crops.bin）を持ってこられません"
    run("mouth.py", {"kuchipaku.py": rd("kuchipaku.py"), "longlib.py": rd("long.py").replace("__FILES__", "{}", 1)}, OUT=M)
run("big.py", {}, INPUT=M, OUT=U); save("大型モデルの学習"); print("大型モデルはここまで", flush=True)
