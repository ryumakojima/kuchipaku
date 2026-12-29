"""Kaggleで会見の動画（Wikimedia Commons・CC BY）を落とし、顔と文を切り出して、前回の続きから学習する。
pipeline.py が FILES に colab/ の中身を入れて送る。Colabでも同じものが動く（colab/start.py から）"""
import csv, glob, json, os, re, shutil, subprocess, sys, tarfile, threading, time
FILES = __FILES__
W = "/tmp/kuchi"; BASE = f"{W}/data"; VIDEOS = f"{BASE}/videos"; MODEL = f"{BASE}/model.pt"; HOME = f"{W}/home"; OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else f"{W}/out"
COLAB = not OUT.startswith("/kaggle"); CUT = float(os.environ.get("CUT_HOURS", 6)); TRAIN = float(os.environ.get("TRAIN_HOURS", 3))
os.environ["MULTIVSR"] = f"{W}/multivsr"
for d in (f"{W}/ckpt", HOME, OUT): os.makedirs(d, exist_ok=True)
for n, c in FILES.items():
    for d in (HOME, W): open(f"{d}/{n}", "w", encoding="utf-8").write(c)
sh = lambda c: subprocess.run(c, shell=True, check=True)
sh(f"{sys.executable} -m pip install -q openai-whisper einops linear-attention-transformer==0.19.1")
sh(f"[ -d {W}/multivsr ] || git clone -q --depth 1 https://github.com/Sindhu-Hegde/multivsr {W}/multivsr")
if COLAB: sh(f"{sys.executable} -m pip install -q kaggle==2.2.6")
import torch
assert torch.cuda.is_available(), "GPUがありません"
def save(s):
    """集めた文・モデルを、Kaggleの自分用データに戻す（Colabのとき）"""
    json.dump(s, open(f"{OUT}/summary.json", "w"))
    with tarfile.open(f"{OUT}/kuchipaku_state.bin", "w") as t: t.add(BASE, "data")
    json.dump({"title": "kuchipaku-colab", "id": "ryumakojima/kuchipaku-colab", "licenses": [{"name": "other"}]}, open(f"{OUT}/dataset-metadata.json", "w"))
    for _ in range(3):
        c = subprocess.run(["kaggle", "datasets", "version", "-p", OUT, "-m", "colab"], capture_output=True, text=True); print(c.stdout[-300:], c.stderr[-300:], flush=True)
        if c.returncode == 0: return
        time.sleep(60)
    sys.exit("Kaggleに戻せませんでした")
if COLAB and not os.path.isdir(VIDEOS):
    sh(f"kaggle datasets download ryumakojima/kuchipaku-colab -f kuchipaku_state.bin -p {W}/in && cd {W}/in && if [ -f kuchipaku_state.bin.zip ]; then unzip -q kuchipaku_state.bin.zip && rm kuchipaku_state.bin.zip; fi")
    with tarfile.open(f"{W}/in/kuchipaku_state.bin") as t: t.extractall(W, filter="data")
if not os.path.isdir(VIDEOS):
    with tarfile.open(max(glob.glob("/kaggle/input/**/kuchipaku_state.bin", recursive=True), key=os.path.getmtime)) as t: t.extractall(W, filter="data")
def get(url, out):
    if not os.path.exists(out): sh(f"wget -q -O {out}.part {url} && mv {out}.part {out}")
get("https://www.robots.ox.ac.uk/~vgg/research/vtp-for-lip-reading/checkpoints/extended_train_data/feature_extractor.pth", f"{W}/ckpt/visual.pth")
get("https://www.robots.ox.ac.uk/~vgg/research/multivsr/model.pth", f"{W}/ckpt/reader.pth")
print("準備OK", torch.cuda.get_device_name(0), torch.cuda.device_count(), "枚 / CPU", os.cpu_count(), "/", len(glob.glob(VIDEOS + "/*.mp4")), "文", flush=True)
IN = f"{W}/inbox"; os.makedirs(IN, exist_ok=True)

#@title 2. 使う動画を決める（Wikimedia Commons・CC BY）
import requests
C = f"{BASE}/collect"; H = {"User-Agent": "kuchipaku/1.0 (https://github.com/ryumakojima/kuchipaku) python-requests"}; API = "https://commons.wikimedia.org/w/api.php"
if "more.py" in FILES: sh(f"cd {W} && {sys.executable} more.py > more.txt 2>&1; tail -n 2 more.txt; {sys.executable} pick.py && cp titles2.json {HOME}/titles.json")      # 一覧をその場で作る
TITLES = json.load(open(f"{HOME}/titles.json", encoding="utf-8"))
held = set(re.findall(r"v=([\w-]{11})", open(f"{C}/heldout.txt").read()))
used = {json.loads(l)["source"] for l in open(f"{C}/done.jsonl", encoding="utf-8")}
rows, skip = [], 0
for i in range(0, len(TITLES), 20):
    q = {"action": "query", "format": "json", "titles": "|".join("File:" + t for t in TITLES[i:i+20]), "prop": "videoinfo|extlinks", "viprop": "url|extmetadata", "ellimit": "max"}
    for p in requests.post(API, data=q, headers=H, timeout=60).json()["query"]["pages"].values():
        if "videoinfo" not in p: print("見つからない:", p.get("title")); continue
        if held & set(re.findall(r"(?:v=|youtu\.be/)([\w-]{11})", json.dumps(p.get("extlinks", [])))): skip += 1; continue      # 実力を測る動画と同じものは使わない
        v = p["videoinfo"][0]; m = v["extmetadata"]; name = re.sub(r"[^\w\-]+", "_", p["title"][5:].rsplit(".", 1)[0])[:70] + "." + v["url"].split("?")[0].rsplit(".", 1)[1]
        rows.append([name, p["title"], re.sub("<[^>]+>", "", m.get("Artist", {}).get("value", "")).strip(), m.get("LicenseShortName", {}).get("value", ""), v["descriptionurl"], v["url"].split("?")[0]])
order = {"File:" + t: n for n, t in enumerate(TITLES)}; rows.sort(key=lambda r: order.get(r[1], 9999))
c0 = list(csv.reader(open(f"{C}/credits.csv", encoding="utf-8"))) if os.path.exists(f"{C}/credits.csv") else [["file", "title", "author", "license", "page", "url"]]; had = {r[0] for r in c0}
csv.writer(open(f"{C}/credits.csv", "w", newline="", encoding="utf-8")).writerows(c0 + [r for r in rows if r[0] not in had])
rows = [r for r in rows if r[0] not in used]; print("使う動画", len(rows), "本 / 確認用と同じなので外した", skip, "本", flush=True)
NEXT = f"{W}/next"; os.makedirs(NEXT, exist_ok=True)
def fetch(part):
    for r in part:
        f = f"{NEXT}/{r[0]}"
        for _ in range(4):
            try:
                with requests.get(r[5], headers=H, stream=True, timeout=120) as g:
                    if g.status_code == 429: time.sleep(int(g.headers.get("Retry-After", 30)) + 5); continue
                    g.raise_for_status()
                    with open(f + ".part", "wb") as o: shutil.copyfileobj(g.raw, o, 1 << 20)
                os.rename(f + ".part", f); break
            except Exception as e: print("落とせない:", r[0], str(e)[:100]); time.sleep(10)
        time.sleep(1)

#@title 3. 顔と文を切り出す
VENV = "/tmp/kuchi/kvenv"
if not os.path.exists(f"{VENV}/ready"):
    sh(f"{sys.executable} -m pip install -q uv"); sh(f"{sys.executable} -m uv venv -q --clear --python 3.12 {VENV}")
    sh(f"{sys.executable} -m uv pip install -q --python {VENV}/bin/python mediapipe==0.10.21 faster-whisper==1.2.1 'av<17' 'yt-dlp[default]' pandas scipy nvidia-cublas-cu12 'nvidia-cudnn-cu12==9.*'")
    open(f"{VENV}/ready", "w").close()
nv = f"{VENV}/lib/python3.12/site-packages/nvidia"
env = {**os.environ, "MPLBACKEND": "Agg", "GLOG_minloglevel": "2", "TF_CPP_MIN_LOG_LEVEL": "2", "PATH": f"{VENV}/bin:" + os.environ["PATH"],
       "LD_LIBRARY_PATH": f"{nv}/cublas/lib:{nv}/cudnn/lib:" + os.environ.get("LD_LIBRARY_PATH", "")}
env.pop("PYTHONPATH", None)
N = 2 if COLAB else min(3, max(1, os.cpu_count() - 1)); BATCH = int(os.environ.get("BATCH", 45)); t0 = time.time(); print("CPU", os.cpu_count(), "→", N, "並列")
for i in range(N):
    d = f"{W}/shard{i}"; os.makedirs(d, exist_ok=True)
    if not os.path.exists(f"{d}/done.jsonl"): shutil.copy(f"{C}/done.jsonl", d)
    json.dump({"use_multivsr": False, "target_minutes": 100000, "max_minutes_per_video": float(os.environ.get("PER", 4)), "scan_minutes": float(os.environ.get("SCAN", 9)), "min_face_px": 56, "turn": 0.22, "shard": [i, N], "out_dir": VIDEOS,
               "state_dir": d, "inbox_dir": IN, "work_dir": f"{W}/work{i}"}, open(f"{W}/config{i}.json", "w"), ensure_ascii=False)
def tally():
    R = [r for i in range(N) if os.path.exists(f"{W}/shard{i}/clips.csv") for r in csv.DictReader(open(f"{W}/shard{i}/clips.csv", encoding="utf-8"))]
    return len({r["source"] for r in R}), len(R), sum(float(r["sec"]) for r in R) / 60
late = lambda: time.time() - t0 > CUT * 3600                       # 時間を区切って、集まったぶんで学習に進む
for b in range(0, len(rows), BATCH):                                # 少しずつ落として、切り出したら消す
    if late(): break
    if b == 0: fetch(rows[:BATCH])
    else: ahead.join()
    for f in glob.glob(f"{NEXT}/*"): (os.remove if f.endswith(".part") else lambda x: shutil.move(x, IN))(f)
    ahead = threading.Thread(target=fetch, args=(rows[b+BATCH:b+2*BATCH],), daemon=True); ahead.start(); ps = []      # 次のぶんは、切り出しながら落としておく
    for i in range(N):
        d = f"{W}/shard{i}"
        ps.append(subprocess.Popen(["nice", "-n", "10", f"{VENV}/bin/python", "-u", f"{W}/collect.py", f"{W}/config{i}.json"], env={**env, "CUDA_VISIBLE_DEVICES": str(i % torch.cuda.device_count())}, stdout=open(f"{d}/log.txt", "a"), stderr=subprocess.STDOUT))
        if i == 0 and b == 0: time.sleep(60)                        # 文字起こしのモデルを1回だけ落とすため、少し待つ
    while any(p.poll() is None for p in ps):
        time.sleep(20)
        if late():
            for p in ps: p.terminate()
            for p in ps: p.wait()
            print("時間なので切り出しはここまで")
    x, y, z = tally(); print(f"  {(time.time()-t0)/60:.0f}分経過: 見た動画 {min(b+BATCH, len(rows))}/{len(rows)}本 / 使えた {x}本・{y}文・{z:.1f}分", flush=True)
    for i, p in enumerate(ps):
        if p.returncode and p.returncode > 0: print(open(f"{W}/shard{i}/log.txt").read()[-1500:])
    assert not all((p.returncode or 0) > 0 for p in ps), "切り出しが止まりました"
    for f in glob.glob(f"{IN}/*"): os.remove(f)
def merge():
    """分担した記録を1つに戻す"""
    for i in range(N):
        d = f"{W}/shard{i}"; main = set(open(f"{C}/done.jsonl", encoding="utf-8"))
        open(f"{C}/done.jsonl", "a", encoding="utf-8").writelines(l for l in open(f"{d}/done.jsonl", encoding="utf-8") if l not in main)
        have = {r["file"] for r in csv.DictReader(open(f"{C}/clips.csv", encoding="utf-8"))}
        with open(f"{C}/clips.csv", "a", newline="", encoding="utf-8") as o:
            if os.path.exists(f"{d}/clips.csv"): csv.writer(o).writerows([r["file"], r["text"], r["sec"], r["source"], r["start_sec"]] for r in csv.DictReader(open(f"{d}/clips.csv", encoding="utf-8")) if r["file"] not in have)
if rows: merge()
def join(ref):
    """同時に動いていたKaggleの結果（文・モデル）が出るのを待って、こちらの文を足す"""
    print("Kaggleの結果を待っています", flush=True); t1 = time.time()
    while True:
        c = subprocess.run(["kaggle", "kernels", "status", ref], capture_output=True, text=True).stdout
        if "COMPLETE" in c: break
        if re.search("ERROR|CANCEL", c) or time.time() - t1 > 5 * 3600: return print("Kaggleの結果が使えないので、こちらだけで進めます", c)
        time.sleep(120)
    D = f"{W}/join"; sh(f"kaggle kernels output {ref} -p {D} --file-pattern '^kuchipaku_state[.]bin$'")
    with tarfile.open(f"{D}/kuchipaku_state.bin") as t: t.extractall(D, filter="data")
    os.remove(f"{D}/kuchipaku_state.bin"); A, B = f"{D}/data", BASE; n = 0
    for f, key in (("clips.csv", "file"), ("credits.csv", "file")):
        old = list(csv.DictReader(open(f"{A}/collect/{f}", encoding="utf-8"))); have = {r[key] for r in old}
        add = [r for r in csv.DictReader(open(f"{B}/collect/{f}", encoding="utf-8")) if r[key] not in have]
        with open(f"{A}/collect/{f}", "a", newline="", encoding="utf-8") as o: csv.DictWriter(o, old[0].keys(), extrasaction="ignore").writerows(add)
        if f == "clips.csv":
            for r in add:
                for x in (r["file"], os.path.splitext(r["file"])[0] + ".txt", os.path.splitext(r["file"])[0] + ".json"):
                    if os.path.exists(f"{B}/videos/{x}"): shutil.copy2(f"{B}/videos/{x}", f"{A}/videos/{x}"); n += x == r["file"]
    main = set(open(f"{A}/collect/done.jsonl", encoding="utf-8"))
    open(f"{A}/collect/done.jsonl", "a", encoding="utf-8").writelines(l for l in open(f"{B}/collect/done.jsonl", encoding="utf-8") if l not in main)
    shutil.rmtree(B); shutil.move(A, B); print("Kaggleの結果に", n, "文を足しました", flush=True)
if os.environ.get("MERGE"): join(os.environ["MERGE"])
if COLAB: save({"at": 1, "mode": "切り出しまで"})       # ここまでを残しておけば、途中で切れても続きからできる

#@title 4. 学習
import sys; sys.path.insert(0, "/tmp/kuchi")
import kuchipaku as k
vis = k.load_visual(f"{W}/ckpt/visual.pth")
model = k.load_reader(f"{W}/ckpt/reader.pth")
clips = k.prepare(VIDEOS, f"{BASE}/cache", vis, model, others=k.load_others(f"{BASE}/collect/clips.csv"), copies=3)
clips = k.matching(model, clips, lambda c: not c["src"].startswith("http"))
b, a = k.train(model, clips, MODEL, epochs=14, lr=2e-5, patience=4, max_hours=TRAIN)

#@title 5. 結果を残す
print(open(MODEL + ".txt", encoding="utf-8").read()[:3000])
m = sum(float(r["sec"]) for r in csv.DictReader(open(f"{BASE}/collect/clips.csv", encoding="utf-8"))) / 60
R = {"at": int(time.time()), "target": 60, "minutes": round(m, 1), "clips": len(glob.glob(VIDEOS + "/*.mp4")), "finished": bool(a), "mode": "学習だけ", "blocked": False,
     "before": list(b.values())[0], "after": list(a.values())[0]}
json.dump(R, open(f"{OUT}/summary.json", "w")); print(R, flush=True)
shutil.copy(MODEL + ".txt", f"{OUT}/result.txt"); shutil.copy(f"{BASE}/collect/credits.csv", OUT)
if COLAB: save(R); print("全部おわり", flush=True)
else:
    with tarfile.open(f"{W}/kuchipaku_state.bin", "w") as t: t.add(BASE, "data")
    shutil.move(f"{W}/kuchipaku_state.bin", f"{OUT}/kuchipaku_state.bin")
