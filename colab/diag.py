"""集めた文の質を調べる: 口の動きと音のずれ、顔の大きさ、読み取り例"""
import csv, glob, os, random, subprocess, sys
import numpy as np, cv2, torch
W = "/tmp/kuchi"; sys.path.insert(0, W); os.environ["MULTIVSR"] = f"{W}/multivsr"
if not os.path.isdir(f"{W}/data/videos"): subprocess.run(f"tar xf {W}/in/kuchipaku_state.bin -C {W} data/videos", shell=True, check=True)
R = list(csv.DictReader(open(f"{W}/data/collect/clips.csv", encoding="utf-8"))); random.Random(1).shuffle(R)
def load(f):
    c = cv2.VideoCapture(f); fps = c.get(5); F = []
    while True:
        ok, x = c.read()
        if not ok: break
        F.append(cv2.resize(x, (224, 224)))
    a = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", f, "-f", "s16le", "-ac", "1", "-ar", "16000", "-"], capture_output=True).stdout, np.int16).astype(np.float32) / 32768
    return fps, np.stack(F), a
def curve(rows, lags=range(-20, 21)):
    S = np.zeros(len(lags)); n = 0
    for r in rows:
        fps, F, a = load(f"{W}/data/videos/{r['file']}"); N = min(len(F), len(a) // 640)
        if N < 60: continue
        g = np.stack([cv2.cvtColor(x, 7) for x in F[:N]]).astype(np.float32)[:, 125:195, 65:160]
        m = np.r_[0, np.abs(np.diff(g, axis=0)).mean((1, 2))]; e = np.log(np.sqrt((a[:N * 640].reshape(N, 640) ** 2).mean(1)) + 1e-3); e = np.abs(np.r_[0, np.diff(e)])
        m, e = [(x - x.mean()) / (x.std() + 1e-6) for x in (np.clip(m, 0, np.percentile(m, 98)), e)]
        S += [np.mean(m[max(0, -l):N - max(0, l)] * e[max(0, l):N - max(0, -l)]) for l in lags]; n += 1
    S /= max(n, 1); return n, S
for name, f in (("YouTube", lambda r: r["source"].startswith("http")), ("会見", lambda r: not r["source"].startswith("http"))):
    rows = [r for r in R if f(r)]; n, S = curve(rows[:70])
    print(name, n, "文 / 音を何フレームずらすと口と一番合うか:", int(np.argmax(S)) - 20, "山の高さ", round(float(S.max()), 3), "|", " ".join(f"{x:.2f}" for x in S[4:37:2]), flush=True)
P = {}
for r in R:
    if not r["source"].startswith("http"): P.setdefault(r["source"], []).append(r)
for s, rows in list(P.items())[:14]:
    n, S = curve(rows[:12]); print("  ", s[:26], n, int(np.argmax(S)) - 20, round(float(S.max()), 2), flush=True)
import kuchipaku as k
m = k.load_reader(f"{W}/ckpt/reader.pth").eval(); cache = torch.load(f"{W}/data/cache/clips.pt", weights_only=False); T = {n[0]: c for n, c in cache["clips"].items()}
row = []
for r in [x for x in R if not x["source"].startswith("http")][:14]:
    if not T.get(r["file"]): print("なし", r["file"]); continue
    c = T[r["file"]][0]
    with torch.no_grad(): l = k.loss_of(m, [c], False).item()
    print(f"{l:.2f} {r['sec']}s {len(c['feats'][0])}f | {c['text']} → {(k.read(m, c['feats'][0], beam=5, n=1) or [''])[0]}", flush=True)
    F = load(f"{W}/data/videos/{r['file']}")[1]; row.append(np.hstack([F[int(i)] for i in np.linspace(0, len(F) - 1, 4)]))
cv2.imwrite(f"{W}/diag.jpg", np.vstack([np.hstack(row[i:i+2]) for i in range(0, len(row) // 2 * 2, 2)]))
