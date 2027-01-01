"""合成データの準備（CPUだけ）。AIが作った実在しない大人の顔（SFHQ-T2I）を選んで切り出し、前に集めた普段の話の音声と組にできるようにする。
結果: faces.pt（顔）, sound.pt（音声と文字の時刻）, real.pt（くらべる用の本物の口元）。確認用の人（daily.py の HOLD）の声は使わない"""
import csv, glob, hashlib, json, multiprocessing as mp, os, random, re, subprocess, sys, tarfile, time
FILES = __FILES__; W = os.environ.get("WORK", "/tmp/prep"); INPUT = os.environ.get("INPUT", "/kaggle/input"); OUT = os.environ.get("OUT", "/kaggle/working"); T0 = time.time(); say = lambda *a: print(f"[{(time.time() - T0) / 60:.0f}分]", *a, flush=True)
HOLD = re.compile("高木 豊|i☆Ris|崇城|Sojo|Harada|matvlive|マイナビ"); NEED = int(os.environ.get("FACES", 3000)); os.makedirs(W, exist_ok=True)
MINOR = re.compile(r"\b(baby|babies|infant|toddler|child|children|kid|kids|boy|girl|teen|teens|teenage|teenager|adolescent|youth|minor|newborn|schoolboy|schoolgirl|student|young|juvenile|preteen|tween)\b", re.I)
ODD = re.compile(r"\b(mask|masked|painting|illustration|cartoon|sketch|drawing|sculpture|statue|anime|hand|hands|scarf|veil|microphone|smoking|cigarette|pipe|eating|drinking|profile|side view)\b", re.I)

def adult(t):
    """説明文から、はっきり大人（25才以上）と分かるものだけ"""
    n = [int(x) for x in re.findall(r"\b(\d{1,3})[- ]?(?:years?|yrs?|y/?o)\b", t, re.I)] + [int(x) for x in re.findall(r"\baged? (?:of )?(\d{1,3})\b", t, re.I)]
    return not MINOR.search(t) and not ODD.search(t) and ((n and min(n) >= 25) or (not n and re.search(r"\b(elderly|middle[- ]aged|senior|old (?:man|woman|male|female)|(?:in (?:his|her|their) (?:thirties|forties|fifties|sixties|seventies|30s|40s|50s|60s|70s)))\b", t, re.I) is not None))

def face(f):
    """顔の目印から、MuseTalk と同じ切り方の枠を作る。正面で、顔が1つのものだけ"""
    import cv2, mediapipe as M, numpy as np
    global DET
    if "DET" not in globals():
        O = M.tasks.vision; DET = O.FaceLandmarker.create_from_options(O.FaceLandmarkerOptions(base_options=M.tasks.BaseOptions(model_asset_path=f"{W}/face.task"), running_mode=O.RunningMode.IMAGE, num_faces=2))
    x = cv2.imread(f)
    if x is None: return None
    r = DET.detect(M.Image(image_format=M.ImageFormat.SRGB, data=cv2.cvtColor(x, cv2.COLOR_BGR2RGB))); H, V = x.shape[:2]
    if len(r.face_landmarks) != 1: return None
    p = np.array([(q.x * V, q.y * H) for q in r.face_landmarks[0]]); oval = p[[10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]]
    x1, x2, low, mid = oval[:, 0].min(), oval[:, 0].max(), p[152][1], p[195][1]; h = low - mid; y1, y2 = mid - h, low + .08 * h; side = (p[1][0] - x1) / max(1, x2 - x1); eye = p[263] - p[33]; roll = abs(np.degrees(np.arctan2(eye[1], eye[0])))
    if x2 - x1 < 220 or h < 90 or not .36 < side < .64 or roll > 12 or y1 < 0: return None
    s = 256 / (y2 - y1); mx, my = .35 * (x2 - x1), .35 * (y2 - y1); a, b, c, d = int(x1 - mx), int(y1 - my), int(x2 + mx), int(y2 + my); pad = max(0, -a, -b, c - V, d - H)
    if pad > 200: return None
    x = cv2.copyMakeBorder(x, pad, pad, pad, pad, cv2.BORDER_REFLECT)[b + pad:d + pad, a + pad:c + pad]; z = cv2.resize(x, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    return {"name": os.path.basename(f), "jpg": cv2.imencode(".jpg", z, [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tobytes(), "box": [int((x1 - a) * s), int((y1 - b) * s), int((x2 - a) * s), int((y2 - b) * s)]}

def wav(job):
    n, f, a, b = job; r = subprocess.run(["ffmpeg", "-v", "error", "-i", f, "-ss", f"{a / 25:.3f}", "-t", f"{(b - a) / 25:.3f}", "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], capture_output=True).stdout
    return n, r

def main():
    import torch, numpy as np
    subprocess.run(f"{sys.executable} -m pip install -q mediapipe; wget -q -O {W}/face.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task", shell=True) if not os.environ.get("NOSETUP") else None
    # 1. 顔
    table = [f for f in glob.glob(f"{INPUT}/**/*.csv", recursive=True) if "SFHQ" in f]; say("顔の表", table[:2]); rows = list(csv.DictReader(open(table[0], encoding="utf-8"))); root = os.path.dirname(table[0])
    ok = [r for r in rows if r["model_used"] in ("FLUX1_schnell", "SDXL") and adult(r["text_prompt"])]; random.Random(0).shuffle(ok); say("顔の画像", len(rows), "→ 条件に合う大人", len(ok)); [print("  例:", r["text_prompt"][:160]) for r in ok[:6]]
    first = glob.glob(f"{root}/**/{ok[0]['image_filename']}", recursive=True); base = os.path.dirname(first[0]); faces = []
    with mp.get_context("fork").Pool(os.cpu_count()) as pool:
        for i, z in enumerate(pool.imap_unordered(face, [f"{base}/{r['image_filename']}" for r in ok[:NEED * 6]], chunksize=4)):
            if z: faces.append(z)
            if i % 1000 == 0: say("  顔", i, "使える", len(faces))
            if len(faces) >= NEED: pool.terminate(); break
    torch.save(faces, f"{OUT}/faces.pt"); say("顔", len(faces), f"{os.path.getsize(f'{OUT}/faces.pt') / 1e6:.0f}MB")
    # 2. 音声
    for f in glob.glob(f"{INPUT}/**/takes.bin", recursive=True):
        d = f"{W}/{'two' if 'more' in f else 'one'}"; os.makedirs(d, exist_ok=True)
        with tarfile.open(f) as t: t.extractall(d, filter="data")
    J = []
    for f in glob.glob(f"{INPUT}/**/talk.pt", recursive=True):
        d = "two" if "choose2" in f else "one"
        for c in torch.load(f, weights_only=False):
            p = f"{W}/{d}/takes/{c['file']}"
            if not HOLD.search(c["who"]) and os.path.exists(p): J.append({"src": c["src"], "who": c["who"], "chars": c["chars"], "text": "".join(x[0] for x in c["chars"]), "path": p, "a": c["from"], "b": c["from"] + len(c["feats"][0])})
    say("音声の材料", len(J), f"{sum(c['b'] - c['a'] for c in J) / 1500:.0f}分"); S = [None] * len(J)
    with mp.get_context("fork").Pool(os.cpu_count()) as pool:
        for n, r in pool.imap_unordered(wav, [(n, c["path"], c["a"], c["b"]) for n, c in enumerate(J)], chunksize=8):
            w = np.frombuffer(r, np.int16)
            if len(w) > 16000 * .5 and np.abs(w).max() > 300: S[n] = {**{k: J[n][k] for k in ("src", "who", "chars", "text")}, "frames": J[n]["b"] - J[n]["a"], "wav": torch.from_numpy(w.copy())}
    S = [x for x in S if x]; torch.save(S, f"{OUT}/sound.pt"); say("音声", len(S), f"{sum(x['frames'] for x in S) / 1500:.0f}分 {os.path.getsize(f'{OUT}/sound.pt') / 1e6:.0f}MB 長さのずれ", max(abs(len(x["wav"]) / 640 - x["frames"]) for x in S))
    # 3. 本物の口元（同じ音声のもの）
    at = {(x["src"], x["text"]): i for i, x in enumerate(S)}; R = []
    for f in glob.glob(f"{INPUT}/**/mouth.pt", recursive=True):
        D = [c for c in torch.load(f, weights_only=False) if c["kind"] == "talk" and (c["src"], c["text"]) in at and 60 <= len(c["video"]) <= 250]; random.Random(1).shuffle(D); seen = {}
        for c in D:
            if seen.get(c["who"], 0) < 25 and len(R) < 100: seen[c["who"]] = seen.get(c["who"], 0) + 1; R.append({**c, "sound": at[(c["src"], c["text"])], "video": c["video"].clone()})
        del D
    torch.save(R, f"{OUT}/real.pt"); say("本物", len(R)); say("全部おわり")

if __name__ == "__main__": main()
