"""大型モデル（AVista）の学習用に、口元だけの映像（88×88）を作る（CPUだけ）。結果は mouth.pt
普段の話 = colab/daily.py の choose が選んだ所（talk.pt）、会見 = 前に切り出した顔（crops.bin）のうち、普段の話と同じくらいの量"""
import glob, hashlib, json, math, multiprocessing as mp, os, random, re, subprocess, sys, tarfile, time
FILES = __FILES__; SLOT = "__SLOT__"      # mouth2 = 2回目に切り出した普段の話だけ（会見は1回目の mouth に入っている） / mouth3 = 1回目に入れなかった会見の残りだけ
W = os.environ.setdefault("KUCHI", "/tmp/kuchi"); INPUT = os.environ.get("INPUT", "/kaggle/input"); OUT = os.environ.get("OUT", "/kaggle/working"); os.environ.setdefault("MULTIVSR", f"{W}/multivsr"); T0 = time.time(); TK, CR = f"{W}/takes", f"{W}/crops"
LIMIT = float(os.environ.get("HOURS", 8)) * 3600; SIZE, IDX = 88, (5, 411, 199, 187)      # 目印の番号と大きさは、AVistaの公式コードと同じ
sh = lambda c: subprocess.run(c, shell=True, check=True); say = lambda *a: print(f"[{(time.time() - T0) / 60:.0f}分]", *a, flush=True)
STOCK = re.compile("と思い|と考えて|いただ|ございま|というふうに|していき|ております|お願い")

def work(job):
    """1つの映像の a〜b コマ目 → 口元の白黒映像。口が見つからないコマが多ければ使わない"""
    import cv2, mediapipe as M, numpy as np
    global DET
    if "DET" not in globals():
        O = M.tasks.vision; DET = O.FaceLandmarker.create_from_options(O.FaceLandmarkerOptions(base_options=M.tasks.BaseOptions(model_asset_path=f"{W}/face.task"), running_mode=O.RunningMode.IMAGE, num_faces=1))
    n, f, a, b = job; cap = cv2.VideoCapture(f); out, miss, last = [], 0, None
    for i in range(b):
        if i < a: cap.grab(); continue
        ok, x = cap.read()
        if not ok: break
        x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
        if x.shape[0] < 256: x = cv2.resize(x, (320, 320), interpolation=cv2.INTER_CUBIC)
        r = DET.detect(M.Image(image_format=M.ImageFormat.SRGB, data=x)); H, V = x.shape[:2]
        if r.face_landmarks:
            p = [r.face_landmarks[0][j] for j in IDX]; X, Y = [q.x * V for q in p], [q.y * H for q in p]; s = int(max(max(X) - min(X), max(Y) - min(Y)) / 2); last = int((min(X) + max(X)) / 2), int((min(Y) + max(Y)) / 2), max(8, s)
        else: miss += 1
        if last is None: out.append(np.zeros((SIZE, SIZE), np.uint8)); continue
        cx, cy, s = last; z = x[max(0, cy - s):cy + s, max(0, cx - s):cx + s]; out.append(cv2.cvtColor(cv2.resize(z, (SIZE, SIZE)), cv2.COLOR_RGB2GRAY) if z.size else np.zeros((SIZE, SIZE), np.uint8))
    cap.release(); return n, np.stack(out) if len(out) >= 10 and miss < .2 * len(out) else None

def main():
    if not os.environ.get("NOSETUP"):
        sh(f"{sys.executable} -m pip install -q openai-whisper einops linear-attention-transformer==0.19.1 mediapipe"); sh(f"[ -d {W}/multivsr ] || git clone -q --depth 1 https://github.com/Sindhu-Hegde/multivsr {W}/multivsr")
        sh(f"wget -q -O {W}/face.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task")
    os.makedirs(W, exist_ok=True)
    for n, c in FILES.items(): open(f"{W}/{n}", "w", encoding="utf-8").write(c)
    for f in glob.glob(f"{INPUT}/**/takes.bin", recursive=True) + glob.glob(f"{INPUT}/**/crops.bin", recursive=True):
        with tarfile.open(f) as t: t.extractall(W, filter="data")
    sys.path.insert(0, W); import torch, kuchipaku as k, longlib as L
    talk = torch.load(glob.glob(f"{INPUT}/**/talk.pt", recursive=True)[0], weights_only=False); far = lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16) % 8 == 0; rnd = random.Random(0); A = []
    for c in talk:
        if os.path.exists(f"{TK}/{c['file']}"): A.append({"kind": "talk", "src": c["src"], "who": c["who"], "chars": c["chars"], "path": f"{TK}/{c['file']}", "a": c["from"], "b": c["from"] + len(c["feats"][0])})
    two = SLOT in ("mouth2", "mouth4"); src = {} if two else json.load(open(f"{W}/src_v.json", encoding="utf-8")); N = {}; [N.update(json.load(open(f))) for f in glob.glob(f"{W}/crop[0-9]*.json")]; good = {}
    for c in [] if two else torch.load(glob.glob(f"{INPUT}/**/long.pt", recursive=True)[0], weights_only=False): good.setdefault(c["src"], []).append(c["text"])      # 口と文が合っていると確かめたものだけ
    P = []
    for f, s in src.items():
        if s.startswith("http") or f not in N or not os.path.exists(f"{TK}/{f[:-4]}.asr") or not os.path.exists(f"{CR}/{f[:-4]}.mp4"): continue
        for ch in L.segments(json.load(open(f"{TK}/{f[:-4]}.asr", encoding="utf-8"))):
            for i, j in k.cuts(ch):
                q = ch[i:j]; t = "".join(x[0] for x in q)
                if not any(t in g for g in good.get(s, [])) or (STOCK.search(t) and not far(s)): continue
                a, b = max(0, int(q[0][1] * 25) - 3), min(N[f], math.ceil(q[-1][2] * 25) + 3); P.append({"kind": "press", "src": s, "who": "会見", "chars": [(c, x - a / 25, y - a / 25, h) for c, x, y, h in q], "path": f"{CR}/{f[:-4]}.mp4", "a": a, "b": b})
    size = sum(c["b"] - c["a"] for c in A); rnd.shuffle(P); use, n, keep = {}, 0, []
    for c in P:                                             # 同じ会見ばかりにならないように。確認用の人は全部で5分くらい
        d = c["b"] - c["a"]; g = far(c["src"]); lim = 25 * 40 if g else 25 * 240
        if use.get(c["src"], 0) > lim or (not g and n > size): continue
        use[c["src"]] = use.get(c["src"], 0) + d; n += 0 if g else d; keep.append(c)
    if SLOT == "mouth3":                                     # 同じ順番で選び直し、選ばれなかったものだけ。1本15分まで
        had = {id(c) for c in keep}; use, keep, A = {}, [], []
        for c in P:
            if id(c) in had or far(c["src"]) or use.get(c["src"], 0) > 25 * 900: continue
            use[c["src"]] = use.get(c["src"], 0) + c["b"] - c["a"]; keep.append(c)
    J = A + keep; rnd.shuffle(J); say(f"普段の話 {len(A)}個 {size / 1500:.0f}分 / 会見 {len(keep)}個 {sum(c['b'] - c['a'] for c in keep) / 1500:.0f}分"); out = []
    with mp.get_context("fork").Pool(int(os.environ.get("CPUS", os.cpu_count()))) as pool:
        for i, (n, v) in enumerate(pool.imap_unordered(work, [(n, c["path"], c["a"], c["b"]) for n, c in enumerate(J)], chunksize=4)):
            if v is not None: c = J[n]; out.append({"video": torch.from_numpy(v), "text": "".join(x[0] for x in c["chars"]), **{q: c[q] for q in ("kind", "src", "who", "chars")}, "held": c["kind"] == "press" and far(c["src"])})
            if i % 300 == 0: say("口元", i, "/", len(J), "使える", len(out))
            if time.time() - T0 > LIMIT: say("時間なので、ここまで"); pool.terminate(); break
    torch.save(out, f"{OUT}/mouth.pt"); say("全部おわり", len(out), "個", {q: f"{sum(len(c['video']) for c in out if c['kind'] == q) / 1500:.0f}分" for q in ("talk", "press")})

if __name__ == "__main__": main()
