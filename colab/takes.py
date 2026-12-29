"""長い会見などから「1人が正面で話している場面」を切り出す（CPUだけ。Kaggleのスクリプトとして5台で手分けする）
文字起こしと学習は、あとで colab/long.py がGPUで行う"""
import csv, glob, hashlib, json, math, multiprocessing as mp, os, re, subprocess, sys, tarfile, time
import cv2, numpy as np
FILES, PART, PARTS = __FILES__, __PART__, __PARTS__
W = os.environ.get("KUCHI", "/tmp/kuchi"); OUT = os.environ.get("OUT", "/kaggle/working"); IN, TK = f"{W}/inbox", f"{W}/takes"
HOURS = float(os.environ.get("HOURS", 3.3)); LIMIT_MIN = 330                 # この1台で使う時間と、集める長さの上限
SCAN, PER = 75 * 60, 12 * 60                                                 # 1本につき調べる長さ・取る長さ（秒）
H = {"User-Agent": "kuchipaku/1.0 (https://github.com/ryumakojima/kuchipaku) python-requests"}; API = "https://commons.wikimedia.org/w/api.php"
YUNET = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
RATE, SMALL = 5, 640                                                         # 1秒に5回、幅640で顔を探す

def probe(f):
    j = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:format=duration", "-of", "json", f], capture_output=True, text=True).stdout)
    return j["streams"][0]["width"], j["streams"][0]["height"], float(j["format"]["duration"])

def pick_face(F, k):
    """その瞬間に、1人だけがはっきり正面を向いていれば (中心x, 中心y, 顔の幅) を元の大きさで返す"""
    if F is None: return None
    F = sorted((f for f in F if f[14] > .8), key=lambda f: -f[2])
    if not F or F[0][2] * k < 64 or (len(F) > 1 and F[1][2] > .7 * F[0][2]): return None
    f = F[0]; e0, e1 = sorted((f[4], f[6])); d = e1 - e0
    if d < .28 * f[2] or not .22 < (f[8] - e0) / d < .78: return None        # 横を向いている
    return (f[0] + f[2] / 2) * k, (f[1] + f[3] / 2) * k, f[2] * k

def runs(P):
    """同じ人が続けて映っている区間。途中の見失いは0.4秒まで"""
    out, cur, last = [], [], None
    for i, p in enumerate(P):
        if p and last and i - last[0] <= 3 and math.hypot(p[0] - last[1][0], p[1] - last[1][1]) < .35 * p[2] and abs(math.log(p[2] / last[1][2])) < .2: cur.append((i, p))
        elif p or (last and i - last[0] > 3):
            if cur: out.append(cur)
            cur = [(i, p)] if p else []
        if p: last = (i, p)
        elif last and i - last[0] > 3: last = None
    if cur: out.append(cur)
    return [r for r in out if r[-1][0] - r[0][0] >= 3 * RATE]

def scan(f, w, h, dur):
    k = w / SMALL; sh = int(round(h / k / 2) * 2); det = cv2.FaceDetectorYN.create(f"{W}/yunet.onnx", "", (SMALL, sh), .7, .3, 50)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "1", "-t", str(min(dur, SCAN)), "-i", f, "-an", "-vf", f"fps={RATE},scale={SMALL}:{sh}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    n, P = SMALL * sh * 3, []
    while True:
        b = p.stdout.read(n)
        if len(b) < n: break
        P.append(pick_face(det.detect(np.frombuffer(b, np.uint8).reshape(sh, SMALL, 3))[1], k))
    p.wait(); return P

def process(job):
    f, name = job; tag = hashlib.md5(name.encode()).hexdigest()[:10]; rows = []; t0 = time.time()
    try:
        w, h, dur = probe(f); P = scan(f, w, h, dur); R = runs(P); total = 0
        for r in R:
            a = 0
            while a < len(r) and total < PER:
                b = a
                while b + 1 < len(r) and r[b + 1][0] - r[a][0] <= 15 * RATE: b += 1
                seg = r[a:b + 1]; a = b + 1; t, d = seg[0][0] / RATE, (seg[-1][0] - seg[0][0]) / RATE
                if d < 3: continue
                X = np.array([p for _, p in seg]); s = np.median(X[:, 2]); x0, y0 = X[:, 0].min() - 1.15 * s, X[:, 1].min() - 1.15 * s; q = max(X[:, 0].max() + 1.15 * s - x0, X[:, 1].max() + 1.15 * s - y0)
                if q > 4 * s: continue                                       # 動きすぎて、口が小さくなる
                q = int(min(q, w, h) // 2 * 2); x, y = int(min(max(0, x0), w - q)), int(min(max(0, y0), h - q)); o = f"{tag}_{int(t * 10):06d}.mp4"
                c = subprocess.run(["ffmpeg", "-y", "-v", "error", "-threads", "1", "-ss", f"{t:.2f}", "-t", f"{d:.2f}", "-i", f, "-vf", f"crop={q}:{q}:{x}:{y},scale=256:256:flags=area,fps=25", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-ac", "1", "-ar", "16000", "-c:a", "aac", "-b:a", "64k", f"{TK}/{o}"], capture_output=True, text=True)
                if c.returncode: continue
                rows.append([o, name, round(t, 2), round(d, 2), round(float(s)), q]); total += d
        note = f"{len(P) / RATE / 60:.0f}分見て {len(rows)}個 {total / 60:.1f}分"
    except Exception as e: note = f"失敗 {str(e)[:120]}"
    return name, rows, f"{note} ({time.time() - t0:.0f}秒)"

def titles():
    import requests
    for a in range(4):
        subprocess.run(f"cd {W} && {sys.executable} more.py > more.txt 2>&1", shell=True)
        if os.path.exists(f"{W}/more.json"): break
        time.sleep(60)
    J = json.load(open(f"{W}/more.json", encoding="utf-8")); T = set(json.load(open(f"{W}/titles.json", encoding="utf-8")))
    ng = "プロレス|試合|戦闘|訓練|共同記者|共同会見|首脳|訪問|式典|サミット|歓迎|晩餐|視察|表敬|サイバー|ダイジェスト|[A-Za-z]{12}|中国新|巴士|HoneyWorks|バス"
    for t, (sec, h, lic, who, q) in J.items():
        if h < 360 or sec < 60 or re.search(ng, t + who): continue
        if "デジタル庁" in who or re.search("会見|メッセージ|教室|談話|所信|年頭|スピーチ|講演|演説|説明|対話|挨拶|あいさつ|インタビュー|講義|解説|報告", t): T.add(t)
    T = sorted(t for t in T if int(hashlib.md5(t.encode()).hexdigest(), 16) % PARTS == PART); held = set(re.findall(r"v=([\w-]{11})", open(f"{W}/heldout.txt").read())); rows = []
    for i in range(0, len(T), 20):
        q = {"action": "query", "format": "json", "titles": "|".join("File:" + t for t in T[i:i+20]), "prop": "videoinfo|extlinks", "viprop": "url|size|extmetadata", "ellimit": "max"}
        for n in range(6):
            r = requests.post(API, data=q, headers=H, timeout=60)
            if r.status_code == 200: break
            time.sleep(10 * 2 ** n)
        for p in r.json()["query"]["pages"].values():
            if "videoinfo" not in p or held & set(re.findall(r"(?:v=|youtu\.be/)([\w-]{11})", json.dumps(p.get("extlinks", [])))): continue      # 実力を測る動画と同じものは使わない
            v = p["videoinfo"][0]; m = v["extmetadata"]; name = re.sub(r"[^\w\-]+", "_", p["title"][5:].rsplit(".", 1)[0])[:70] + "." + v["url"].split("?")[0].rsplit(".", 1)[1]
            rows.append([name, p["title"], re.sub("<[^>]+>", "", m.get("Artist", {}).get("value", "")).strip(), m.get("LicenseShortName", {}).get("value", ""), v["descriptionurl"], v["url"].split("?")[0]])
    return sorted(rows, key=lambda r: hashlib.md5(r[0].encode()).hexdigest(), reverse=bool(os.environ.get("REV")))      # REV = 後ろから。ほかの台と重なりにくくする

def fetch(r):
    import requests
    f = f"{IN}/{r[0]}"
    for _ in range(5):
        try:
            with requests.get(r[5], headers=H, stream=True, timeout=120) as g:
                if g.status_code == 429: time.sleep(int(g.headers.get("Retry-After", 30)) + 5); continue
                g.raise_for_status()
                with open(f + ".part", "wb") as o:
                    for c in g.iter_content(1 << 20): o.write(c)
            os.rename(f + ".part", f); return f
        except Exception as e: err = str(e)[:100]; time.sleep(10)
    print("落とせない:", r[0], err, flush=True)

def main():
    import requests
    t0 = time.time(); [os.makedirs(d, exist_ok=True) for d in (W, IN, TK, OUT)]
    for n, c in FILES.items(): open(f"{W}/{n}", "w", encoding="utf-8").write(c)
    held = b""
    for f in glob.glob(os.environ.get("INPUT", "/kaggle/input") + "/**/kuchipaku_state.bin", recursive=True):            # 実力を測る動画の一覧
        with tarfile.open(f) as t:
            for m in t:
                if m.name.endswith("collect/heldout.txt"): held = t.extractfile(m).read(); break
    assert held, "実力を測る動画の一覧がありません"
    open(f"{W}/heldout.txt", "wb").write(held)
    open(f"{W}/yunet.onnx", "wb").write(requests.get(YUNET, timeout=60).content)
    rows = titles(); n = os.cpu_count(); print(f"{PART + 1}/{PARTS}台目: 動画 {len(rows)}本 / CPU {n}", flush=True)
    F = csv.writer(open(f"{OUT}/takes.csv", "w", newline="", encoding="utf-8")); F.writerow(["file", "source", "start_sec", "sec", "face", "side"]); used, total, seen = set(), 0, 0
    with mp.Pool(n) as pool:
        run, it, live = [], iter(rows), True
        while live or run:
            while live and len(run) < n + 1:
                if time.time() - t0 > HOURS * 3600 or total > LIMIT_MIN * 60: live = False; print("ここまで", flush=True); break
                r = next(it, None)
                if r is None: live = False; break
                f = fetch(r)
                if f: run.append((f, r, pool.apply_async(process, ((f, r[0]),))))
            for x in [x for x in run if x[2].ready()]:
                name, out, note = x[2].get(); run.remove(x); os.remove(x[0]); F.writerows(out); seen += 1; total += sum(o[3] for o in out)
                if out: used.add(name)
                print(f"[{(time.time() - t0) / 60:.0f}分 {seen}/{len(rows)}本 計{total / 60:.0f}分] {name[:40]} {note}", flush=True)
            time.sleep(1)
            if time.time() - t0 > (HOURS + .7) * 3600: pool.terminate(); print("残りは打ち切り"); break
    csv.writer(open(f"{OUT}/credits.csv", "w", newline="", encoding="utf-8")).writerows([["file", "title", "author", "license", "page", "url"]] + [r for r in rows if r[0] in used])
    with tarfile.open(f"{OUT}/takes.bin", "w") as t: t.add(TK, "takes")
    json.dump({"minutes": round(total / 60, 1), "sources": len(used), "takes": len(glob.glob(TK + "/*.mp4"))}, open(f"{OUT}/summary.json", "w")); print("終わり", open(f"{OUT}/summary.json").read())

if __name__ == "__main__": main()
