"""自分の口パク動画を文ごとに区切って、今のモデルに読ませる: python mine.py 動画 作業場所 モデル"""
import sys, os, json, subprocess, numpy as np
sys.path.insert(0, "/tmp/kuchi"); os.environ["MULTIVSR"] = "/tmp/kuchi/multivsr"
import cv2, torch, kuchipaku as k
from scipy.io import wavfile
SRC, W, MODEL = sys.argv[1:4]; SCRIPT = sys.argv[4]; os.makedirs(W, exist_ok=True)
def runs(on, gap, least):
    out = []
    for i, v in enumerate(on):
        if not v: continue
        if out and i - out[-1][1] <= gap: out[-1][1] = i
        else: out.append([i, i])
    return [(a, b + 1) for a, b in out if b - a >= least]
if not os.path.exists(W + "/seg.json"):
    # iPhoneの空間オーディオは読めないので外す
    v = W + "/v.mp4"; A = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index,codec_name", "-of", "csv=p=0", SRC], capture_output=True, text=True).stdout.split(); A = [q.split(",")[0] for q in A if "aac" in q or "pcm" in q or "alac" in q]; subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", SRC, "-map", "0:v:0", *(["-map", "0:" + A[0]] if A else []), "-c", "copy", W + "/src.mov"], check=True); k.to_25fps(W + "/src.mov", v); tr = k.face_track(v); n = len(tr)
    faces = [k.crop_face(f, *t, "tight") if not np.isnan(t).any() else np.zeros((160, 160, 3), np.uint8) for f, t in zip(k.frames_of(v), tr)]
    faces = np.stack(faces[:n]); np.save(W + "/faces.npy", faces)
    g = np.stack([cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (5, 5), 0) for f in faces]).astype(np.float32)[:, 85:140, 45:115]
    mo = np.r_[0, np.abs(np.diff(g, axis=0)).mean((1, 2))]; mo = np.convolve(mo, np.ones(7) / 7, "same")
    au = np.zeros(n); r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", v, "-vn", "-ac", "1", "-ar", "16000", W + "/a.wav"])
    if r.returncode == 0:
        x = wavfile.read(W + "/a.wav")[1].astype(np.float32) / 32768; m = min(n, len(x) // 640)
        au[:m] = 20 * np.log10(np.sqrt((x[:m * 640].reshape(m, 640) ** 2).mean(1)) + 1e-5)
    lo, hi = np.percentile(au, [15, 90]); ml, mh = np.percentile(mo, [15, 90])
    sa = runs(au > lo + (hi - lo) * 0.45, 22, 8); sm = runs(mo > ml + (mh - ml) * 0.35, 22, 12)
    print("frames", n, "sec", round(n / 25, 1), "face ok", round(float((~np.isnan(tr[:, 0])).mean()), 3), "face px", round(float(np.nanmedian(tr[:, 2]) * 2)))
    print("audio dB", round(lo, 1), round(hi, 1), "segments", len(sa)); print([(round(a / 25, 1), round(b / 25, 1)) for a, b in sa])
    print("mouth", round(float(ml), 2), round(float(mh), 2), "segments", len(sm)); print([(round(a / 25, 1), round(b / 25, 1)) for a, b in sm])
    json.dump({"audio": sa, "mouth": sm, "voice": bool(hi - lo > 15)}, open(W + "/seg.json", "w"), default=int)
    cv2.imwrite(W + "/sheet.jpg", np.hstack([faces[int(i)] for i in np.linspace(0, n - 1, 8)])[:, :, ::-1])
S = [l.strip() for l in open(SCRIPT, encoding="utf-8") if l.strip()]; seg = json.load(open(W + "/seg.json")); print("声あり" if seg["voice"] else "声なし（口パク）"); seg = seg["audio" if seg["voice"] else "mouth"]
faces = np.load(W + "/faces.npy"); vis = k.load_visual("/tmp/kuchi/ckpt/visual.pth"); m = k.load_reader(MODEL).eval()
e = t = 0; bad = 0
X = [k.features(vis, faces[max(0, a - 4):b + 5]) for a, b in seg]; T = [k.clean(s) for s in S]
with torch.no_grad(): L = np.array([[k.loss_of(m, [{"feats": [x], "text": s}], False).item() * len(k.tok.encode(k.spell(s))) for s in T] for x in X])
# monotone match of segments to sentences (retakes allowed: the last take wins)
N, M = L.shape; D = np.full((N, M), np.inf); P = np.zeros((N, M), int)
for i in range(N):
    for j in range(M):
        c = [(0 if j == 0 else np.inf, -1)] if i == 0 else [(D[i - 1, j], j)] + ([(D[i - 1, j - 1], j - 1)] if j else [])
        b = min(c); D[i, j] = b[0] + L[i, j]; P[i, j] = b[1]
j = int(np.argmin(D[-1])); own = [0] * N
for i in range(N - 1, -1, -1): own[i] = j; j = P[i, j] if i else j
json.dump(own, open(W + "/own.json", "w"), default=int)
for i, (x, j) in enumerate(zip(X, own)):
    r = k.read(m, x, 10, 3); c = k.cer(T[j], (r or [""])[0]); last = i == N - 1 or own[i + 1] != j
    if last: e += c; t += len(T[j]); bad += 1
    print(f"{j+1:2d} {'' if last else '(retake) '}{T[j]} | {' / '.join(r)} | {round(100 * c / len(T[j]))}%", flush=True)
print("sentences", bad, "CER", round(100 * e / t, 1))
