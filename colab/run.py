"""Colabから呼ばれる本体。HOME = Driveの「口パク作業」フォルダ"""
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
    for f in sorted(glob.glob("/content/drive/MyDrive/口パク自分/*.*")):
        n = os.path.basename(f).rsplit(".", 1)[0]
        r = subprocess.run(["python3", f"{W}/mine.py", f, f"{W}/mine_{n}", model, f"{HOME}/script.txt"], capture_output=True, text=True)
        o = r.stdout + (r.stderr[-1500:] if r.returncode else ""); print("=====", n, tag); print(o, flush=True)
        open(f"{HOME}/読み取り_{n}_{tag}.txt", "w", encoding="utf-8").write(o)
        if os.path.exists(f"{W}/mine_{n}/sheet.jpg"): shutil.copy(f"{W}/mine_{n}/sheet.jpg", f"{HOME}/{n}.jpg")
read_mine("学習前", MODEL)

IN = f"{W}/inbox"; os.makedirs(IN, exist_ok=True)
for f in glob.glob("/content/drive/MyDrive/口パク動画/*.*"):      # 長い動画は12分ずつに分ける（1本から3分ずつ使う）
    n = re.sub(r"[^\w\-]+", "_", os.path.basename(f).rsplit(".", 1)[0])[:50]
    if not glob.glob(f"{IN}/{n}_*"): subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", f, "-map", "0:v:0", "-map", "0:a:0", "-c", "copy", "-f", "segment", "-segment_time", "720", "-reset_timestamps", "1", f"{IN}/{n}_%d.mp4"])

#@title 2. 会見の動画を落とす（Wikimedia Commons・CC BY）
import requests
TITLES = json.load(open(f"{HOME}/titles.json", encoding="utf-8"))
IN = f"{W}/inbox"; os.makedirs(IN, exist_ok=True)
H = {"User-Agent": "kuchipaku/1.0 (https://github.com/ryumakojima/kuchipaku) python-requests"}; API = "https://commons.wikimedia.org/w/api.php"
held = set(re.findall(r"v=([\w-]{11})", open(f"{BASE}/collect/heldout.txt").read()))
used = {json.loads(l)["source"] for l in open(f"{BASE}/collect/done.jsonl", encoding="utf-8")}
rows, skip = [], 0
for i in range(0, len(TITLES), 20):
    q = {"action": "query", "format": "json", "titles": "|".join("File:" + t for t in TITLES[i:i+20]), "prop": "videoinfo|extlinks", "viprop": "url|extmetadata", "ellimit": "max"}
    for p in requests.get(API, params=q, headers=H, timeout=60).json()["query"]["pages"].values():
        if "videoinfo" not in p: print("見つからない:", p.get("title")); continue
        if held & set(re.findall(r"(?:v=|youtu\.be/)([\w-]{11})", json.dumps(p.get("extlinks", [])))): skip += 1; continue      # 実力を測る動画と同じものは使わない
        v = p["videoinfo"][0]; m = v["extmetadata"]; name = re.sub(r"[^\w\-]+", "_", p["title"][5:].rsplit(".", 1)[0])[:70] + "." + v["url"].split("?")[0].rsplit(".", 1)[1]
        rows.append([name, p["title"], re.sub("<[^>]+>", "", m.get("Artist", {}).get("value", "")).strip(), m.get("LicenseShortName", {}).get("value", ""), v["descriptionurl"], v["url"].split("?")[0]])
csv.writer(open(f"{BASE}/collect/credits.csv", "w", newline="", encoding="utf-8")).writerows([["file", "title", "author", "license", "page", "url"]] + rows)
t0 = time.time()
for n, r in enumerate(rows, 1):
    f = f"{IN}/{r[0]}"
    if r[0] in used or os.path.exists(f): continue
    for k in range(4):
        with requests.get(r[5], headers=H, stream=True, timeout=120) as g:
            if g.status_code == 429: time.sleep(int(g.headers.get("Retry-After", 30)) + 5); continue
            g.raise_for_status()
            with open(f + ".part", "wb") as o: shutil.copyfileobj(g.raw, o, 1 << 20)
        os.rename(f + ".part", f); break
    time.sleep(1)
    if n % 15 == 0: print(f"  {n}/{len(rows)}本（{(time.time()-t0)/60:.0f}分）", flush=True)
print("落とした動画", len(glob.glob(IN + "/*.*")), "本 / 確認用と同じなので外した", skip, "本")

#@title 3. 顔と文を切り出す
VENV = "/tmp/kuchi/kvenv"
if not os.path.exists(f"{VENV}/ready"):
    sh("pip install -q uv"); sh(f"uv venv -q --clear --python 3.12 {VENV}")
    sh(f"uv pip install -q --python {VENV}/bin/python mediapipe==0.10.21 faster-whisper==1.2.1 'av<17' 'yt-dlp[default]' pandas scipy nvidia-cublas-cu12 'nvidia-cudnn-cu12==9.*'")
    open(f"{VENV}/ready", "w").close()
nv = f"{VENV}/lib/python3.12/site-packages/nvidia"
env = {**os.environ, "MPLBACKEND": "Agg", "GLOG_minloglevel": "2", "TF_CPP_MIN_LOG_LEVEL": "2", "PATH": f"{VENV}/bin:" + os.environ["PATH"],
       "LD_LIBRARY_PATH": f"{nv}/cublas/lib:{nv}/cudnn/lib:" + os.environ.get("LD_LIBRARY_PATH", "")}
env.pop("PYTHONPATH", None)
N = min(4, max(2, os.cpu_count() // 2)); C = f"{BASE}/collect"; ps = []; base = len(open(f"{C}/done.jsonl").readlines()); print("CPU", os.cpu_count(), "→", N, "並列"); t0 = time.time()
for i in range(N):
    d = f"{W}/shard{i}"; os.makedirs(d, exist_ok=True)
    if not os.path.exists(f"{d}/done.jsonl"): shutil.copy(f"{C}/done.jsonl", d)
    json.dump({"use_multivsr": False, "target_minutes": 100000, "max_minutes_per_video": 3, "scan_minutes": 7, "min_face_px": 56, "turn": 0.22, "shard": [i, N], "out_dir": VIDEOS,
               "state_dir": d, "inbox_dir": IN, "work_dir": f"{W}/work{i}"}, open(f"{W}/config{i}.json", "w"), ensure_ascii=False)
    ps.append(subprocess.Popen([f"{VENV}/bin/python", "-u", f"{W}/collect.py", f"{W}/config{i}.json"], env=env, stdout=open(f"{d}/log.txt", "a"), stderr=subprocess.STDOUT))
    if i == 0: time.sleep(60)                 # 文字起こしのモデルを1回だけ落とすため、少し待つ
def merge():
    """分担した記録を1つに戻して、途中経過をDriveに残す"""
    for i in range(N):                            # 分担した記録を1つに戻す
        d = f"{W}/shard{i}"; main = set(open(f"{C}/done.jsonl", encoding="utf-8"))
        open(f"{C}/done.jsonl", "a", encoding="utf-8").writelines(l for l in open(f"{d}/done.jsonl", encoding="utf-8") if l not in main)
        have = {r["file"] for r in csv.DictReader(open(f"{C}/clips.csv", encoding="utf-8"))}
        with open(f"{C}/clips.csv", "a", newline="", encoding="utf-8") as o:
            csv.writer(o).writerows([r["file"], r["text"], r["sec"], r["source"], r["start_sec"]] for r in csv.DictReader(open(f"{d}/clips.csv", encoding="utf-8")) if r["file"] not in have)
    sh(f"tar cf /tmp/part.tar -C {BASE} videos collect && cp /tmp/part.tar '{HOME}/part.tmp' && mv '{HOME}/part.tmp' '{HOME}/part.tar'")
last = time.time()
def tally():
    R = [r for i in range(N) if os.path.exists(f"{W}/shard{i}/clips.csv") for r in csv.DictReader(open(f"{W}/shard{i}/clips.csv", encoding="utf-8"))]
    return len({r["source"] for r in R}), len(R), sum(float(r["sec"]) for r in R) / 60
while any(p.poll() is None for p in ps):
    time.sleep(120); a, b, c = tally(); seen = sum(len(open(f"{W}/shard{i}/done.jsonl").readlines()) for i in range(N)) - N * base
    print(f"  {(time.time()-t0)/60:.0f}分経過: 見た動画 {seen}本 / 使えた {a}本・{b}文・{c:.1f}分", flush=True)
    if time.time() - last > 900: merge(); last = time.time()
for i, p in enumerate(ps):
    if p.returncode: print(open(f"{W}/shard{i}/log.txt").read()[-1500:])
assert not all(p.returncode for p in ps), "切り出しが止まりました"
merge()

#@title 4. 学習
import sys; sys.path.insert(0, "/tmp/kuchi")
import kuchipaku as k
vis = k.load_visual(f"{W}/ckpt/visual.pth")
model = k.load_reader(f"{W}/ckpt/reader.pth")
clips = k.prepare(VIDEOS, f"{BASE}/cache", vis, model, others=k.load_others(f"{BASE}/collect/clips.csv"), copies=2)
clips = k.matching(model, clips, lambda c: not c["src"].startswith("http"))
b, a = k.train(model, clips, MODEL, epochs=30, lr=5e-5, patience=4, max_hours=4)

#@title 5. 結果をKaggleの自分用データに戻して、GPUを切る
from google.colab import runtime
print(open(MODEL + ".txt", encoding="utf-8").read()[:3000])
del model, vis, clips; torch.cuda.empty_cache()
read_mine("学習後", MODEL)
if save((list(b.values())[0], list(a.values())[0])):
    if os.path.exists(f"{HOME}/part.tar"): os.remove(f"{HOME}/part.tar")      # 完成品に入ったので、途中経過はいらない
    runtime.unassign()
