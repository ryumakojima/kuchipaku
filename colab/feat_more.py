"""口の特徴を出す仕事を、後ろから手伝う: python3 feat_more.py 番号 台数 tight|wide（long.py の feat が動いているあいだだけ）
終わった動画は、結果を保存してから名前を変える。先に動いているほうは、その動画を飛ばす"""
import glob, hashlib, os, subprocess, sys
import numpy as np, torch
W = "/tmp/kuchi"; sys.path.insert(0, W); import kuchipaku as k
r, n, fr = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; vis = k.load_visual(W + "/ckpt/visual.pth"); out, done, part = {}, [], 0
busy = lambda: subprocess.run(["pgrep", "-f", f"{W}/feat.py"], capture_output=True).returncode == 0
def put():
    global out, done, part
    torch.save(out, f"{W}/tmp{r}.part"); os.rename(f"{W}/tmp{r}.part", f"{W}/feat_m{r}_{part}.pt"); part += 1
    for f in done: os.rename(f, f + ".done")
    print("手伝い", r, part * 20, flush=True); out, done = {}, []
for f in sorted(glob.glob(W + "/takes/*.mp4"), key=lambda f: hashlib.md5(f.encode()).hexdigest(), reverse=True)[r::n]:
    if not busy(): sys.exit()                     # もう次に進んでいる
    try:
        tr = k.face_track(f)
        if len(tr) >= 25 and not np.isnan(tr).any(): out[os.path.basename(f)] = k.cut(f, tr, [(0, len(tr), "x")], vis, 2, fr)[0]["feats"]
    except Exception as e: print(f, str(e)[-200:])
    done.append(f)
    if len(done) == 20: put()
