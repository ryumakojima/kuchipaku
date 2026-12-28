"""自分の動画を今のモデルに読ませるだけ（軽い）。HOME = Driveの「口パク作業」フォルダ"""
HOME = "/content/drive/MyDrive/口パク作業"
import re
#@title 1. 前回の続きを持ってくる
import os, glob, csv, json, shutil, subprocess, tarfile, torch, time
from google.colab import userdata
os.environ["KAGGLE_API_TOKEN"] = userdata.get("KAGGLE_API_TOKEN")
W = "/tmp/kuchi"; BASE = f"{W}/data"; VIDEOS = f"{BASE}/videos"; MODEL = f"{BASE}/model.pt"
os.environ["MULTIVSR"] = f"{W}/multivsr"
os.makedirs(f"{W}/ckpt", exist_ok=True)
assert torch.cuda.is_available(), "ランタイム → ランタイムのタイプを変更 → GPU を選んでください"
sh = lambda c: subprocess.run(c, shell=True, check=True)
sh("pip install -q kaggle==2.2.6 openai-whisper einops linear-attention-transformer==0.19.1")
sh(f"[ -d {W}/multivsr ] || git clone -q --depth 1 https://github.com/Sindhu-Hegde/multivsr {W}/multivsr")
if not os.path.isdir(VIDEOS):
    if subprocess.run(f"kaggle datasets download ryumakojima/kuchipaku-colab -f kuchipaku_state.bin -p {W}/in && cd {W}/in && if [ -f kuchipaku_state.bin.zip ]; then unzip -q kuchipaku_state.bin.zip; fi", shell=True).returncode:
        sh(f"kaggle kernels output ryumakojima/kuchipaku-d -p {W}/in --file-pattern '^kuchipaku_state[.]bin$'")
    with tarfile.open(glob.glob(f"{W}/in/**/kuchipaku_state.bin", recursive=True)[0]) as t: t.extractall(W, filter="data")
def get(url, out):
    if not os.path.exists(out): sh(f"wget -q -O {out}.part {url} && mv {out}.part {out}")
get("https://www.robots.ox.ac.uk/~vgg/research/vtp-for-lip-reading/checkpoints/extended_train_data/feature_extractor.pth", f"{W}/ckpt/visual.pth")
get("https://www.robots.ox.ac.uk/~vgg/research/multivsr/model.pth", f"{W}/ckpt/reader.pth")
if os.path.exists(f"{HOME}/part.tar"): sh(f"tar xf '{HOME}/part.tar' -C {BASE}"); print("前回の途中から続けます")
for f in ("collect.py", "kuchipaku.py", "mine.py"): shutil.copy(f"{HOME}/{f}", W)
print("準備OK", torch.cuda.get_device_name(0), len(glob.glob(VIDEOS + "/*.mp4")), "文")
def save(done=None):
    """集めた文・モデル・途中経過をKaggleの自分用データに置く"""
    U = f"{W}/up"; os.makedirs(U, exist_ok=True)
    m = sum(float(r["sec"]) for r in csv.DictReader(open(f"{BASE}/collect/clips.csv", encoding="utf-8"))) / 60
    json.dump({"at": int(time.time()) if done else 1, "target": 60, "minutes": round(m, 1), "clips": len(glob.glob(VIDEOS + "/*.mp4")), "finished": bool(done and done[1]),
               "mode": "学習だけ", "blocked": False, "before": done and done[0], "after": done and done[1]}, open(f"{U}/summary.json", "w"))
    if os.path.exists(MODEL + ".txt"): shutil.copy(MODEL + ".txt", f"{U}/result.txt")
    with tarfile.open(f"{U}/kuchipaku_state.bin", "w") as t: t.add(BASE, "data")
    json.dump({"title": "kuchipaku-colab", "id": "ryumakojima/kuchipaku-colab", "licenses": [{"name": "other"}]}, open(f"{U}/dataset-metadata.json", "w"))
    r = subprocess.run(f"kaggle datasets version -p {U} -m colab", shell=True, capture_output=True, text=True); print(r.stdout[-300:], r.stderr[-300:])
    return r.returncode == 0

def read_mine(tag, model):
    """「口パク自分」の動画を読ませて、結果をDriveに残す"""
    new = {}
    for f in sorted(glob.glob("/content/drive/MyDrive/口パク自分/*.*"), key=os.path.getmtime): new[re.sub(r"[ _]?\(\d+\)$", "", os.path.basename(f).rsplit(".", 1)[0])] = f      # 入れ直した動画は、新しいほうだけ
    for n, f in sorted(new.items(), key=lambda x: -os.path.getmtime(x[1])):
        print(n, os.path.basename(f), round(os.path.getsize(f) / 1e6), "MB", flush=True)
        r = subprocess.run(["python3", f"{W}/mine.py", f, f"{W}/mine_{n}", model, f"{HOME}/script.txt"], capture_output=True, text=True)
        o = r.stdout + (r.stderr[-1500:] if r.returncode else ""); print("=====", n, tag); print(o, flush=True)
        open(f"{HOME}/読み取り_{n}_{tag}.txt", "w", encoding="utf-8").write(o)
        if os.path.exists(f"{W}/mine_{n}/sheet.jpg"): shutil.copy(f"{W}/mine_{n}/sheet.jpg", f"{HOME}/{n}.jpg")
read_mine("学習前", MODEL)
