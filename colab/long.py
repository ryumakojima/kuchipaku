"""切り出した「話している場面」（colab/takes.py の出力）を文字起こしして、まとめて学習する（KaggleのGPU 2枚）"""
import csv, glob, json, math, os, re, shutil, subprocess, sys, tarfile, time
FILES = __FILES__
W = os.environ.get("KUCHI", "/tmp/kuchi"); BASE, OUT, TK = f"{W}/data", os.environ.get("OUT", "/kaggle/working"), f"{W}/takes"; INPUT = os.environ.get("INPUT", "/kaggle/input"); T0 = time.time()
os.environ["MULTIVSR"] = os.environ.get("MULTIVSR", f"{W}/multivsr"); sh = lambda c: subprocess.run(c, shell=True, check=True); say = lambda *a: print(f"[{(time.time() - T0) / 60:.0f}分]", *a, flush=True)
for d in (f"{W}/ckpt", OUT, TK): os.makedirs(d, exist_ok=True)
for n, c in FILES.items(): open(f"{W}/{n}", "w", encoding="utf-8").write(c)

ASR = r'''
import glob, hashlib, json, os, subprocess, sys, time
import numpy as np
from faster_whisper import WhisperModel
def sound(f):        # faster-whisperの読み込み（PyAV）は新しい版で動かないので、ffmpegで読む
    b = subprocess.run(["ffmpeg", "-v", "error", "-i", f, "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(b, np.int16).astype(np.float32) / 32768
bad = 0
r, n, d = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; m = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16"); t0 = time.time(); LIM = 1.7
for i, f in enumerate(sorted(glob.glob(d + "/*.mp4"), key=lambda f: hashlib.md5(f.encode()).hexdigest())[r::n]):      # いろいろな動画が混ざる順。時間切れでも偏らない
    if time.time() - t0 > LIM * 3600: print("時間なので、ここまで", r, i, flush=True); break
    o = f[:-4] + ".asr"
    if os.path.exists(o): continue
    try:
        S, _ = m.transcribe(sound(f), language="ja", beam_size=3, word_timestamps=True, condition_on_previous_text=False)
        W = [(round(w.start, 3), round(w.end, 3), w.word, round(w.probability, 2), s.no_speech_prob > .7 or s.compression_ratio > 2.2) for s in S for w in s.words or []]
    except Exception as e:
        print(f, e, flush=True); W = []; bad += 1
        if bad > 20 and bad > i / 5: sys.exit("文字起こしの失敗が多すぎます")
    json.dump(W, open(o, "w", encoding="utf-8"), ensure_ascii=False)
    if i % 500 == 0: print("文字起こし", r, i, f"{(time.time() - t0) / 60:.0f}分", flush=True)
'''
FEAT = r'''
import glob, hashlib, os, sys, time
import torch
sys.path.insert(0, os.environ["KUCHI"]); import kuchipaku as k
r, n, d, fr = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]; vis = k.load_visual(os.environ["KUCHI"] + "/ckpt/visual.pth"); out = {}
import numpy as np
t0 = time.time(); LIM = 3.2; CP = 2 if len(glob.glob(d + "/*.mp4")) < 5000 else 1      # 場面が多いときは、左右反転などの水増しより、場面の数を優先する
for i, f in enumerate(sorted(glob.glob(d + "/*.mp4"), key=lambda f: hashlib.md5(f.encode()).hexdigest())[r::n]):      # いろいろな動画が混ざる順。時間切れでも偏らない
    if time.time() - t0 > LIM * 3600: print("時間なので、ここまで", r, i, flush=True); break
    try:
        tr = k.face_track(f)
        if len(tr) < 25 or np.isnan(tr).any(): continue
        out[os.path.basename(f)] = k.cut(f, tr, [(0, len(tr), "x")], vis, CP, fr)[0]["feats"]
    except Exception as e: print(f, str(e)[-200:])
    if i % 500 == 0: print("口の特徴", r, i, f"{(time.time() - t0) / 60:.0f}分", flush=True)
torch.save(out, os.environ["KUCHI"] + f"/feat{r}.pt")
'''

def segments(words):
    """文字起こし → 使える続きの範囲ごとの [(文字, 始まり, 終わり, 単語の頭か)]。数字・長い間・自信のない所で切る"""
    import kuchipaku as k
    out, cur = [], []
    for a, b, w, p, bad in words:
        t = k.clean(w)
        if bad or p < .2 or re.search(r"[0-9]|[a-z]{4}", t) or b - a > 2 or (cur and a - cur[-1][2] > 1): out.append(cur); cur = []
        if not (bad or p < .2 or re.search(r"[0-9]|[a-z]{4}", t) or b - a > 2): cur += k.spread([(a, b, w)])
    out.append(cur)
    ja = lambda c: len(re.findall("[ぁ-んァ-ヶー一-龠々]", "".join(x[0] for x in c))) >= .8 * len(c)      # 英語の演説などは使わない
    return [c for c in out if len(c) >= 6 and ja(c) and 2.5 < len(c) / max(.1, c[-1][2] - c[0][1]) < 14]

def sub(feats, ch, src):
    """場面の一部を、文と映像の時刻をそろえて取り出す"""
    a, b = max(0, int(ch[0][1] * 25) - 3), math.ceil(ch[-1][2] * 25) + 3; o = a / 25
    return {"feats": [x[a:b] for x in feats], "text": "".join(c[0] for c in ch), "src": src, "chars": [(c, s - o, e - o, h) for c, s, e, h in ch]}

def matched(model, clips, batch=48):
    """口と文が合っている部分だけを残す（別の人の口で読んだときより、ちゃんと合っているか）。gain = 口がどれだけ手がかりになっているか"""
    import random, torch, torch.nn.functional as F, kuchipaku as k
    P = [(n, i, j, k.crop(c, i, j)) for n, c in enumerate(clips) for i, j in k.cuts(c["chars"])]; P = [p for p in P if len(p[3]["feats"][0]) >= 10]; P.sort(key=lambda p: len(p[3]["feats"][0])); rnd = random.Random(0); ok = {}
    def loss(items):
        X, M, Y = k.batchify(items, False); inp = Y[:, :-1].clamp(min=0); o = Y[:, 1:].clone(); o[:, :len(k.PROMPT) - 1] = -100
        tm = (Y[:, None, :-1] != -100) & k._dl.subsequent_mask(inp.shape[1]).to(k.DEV)
        with k.amp(): g = model(X, inp, M, tm.long())
        l = F.cross_entropy(g.float(), o.reshape(-1), ignore_index=-100, reduction="none").view(len(items), -1); return (l.sum(1) / (o != -100).sum(1)).tolist()
    model.eval()
    with torch.no_grad():
        for b in range(0, len(P), batch):
            B = P[b:b + batch]; a = loss([p[3] for p in B]); O = []
            for p in B:
                q = rnd.choice(P)
                for _ in range(8):
                    if clips[q[0]]["src"] != clips[p[0]]["src"]: break
                    q = rnd.choice(P)
                x = q[3]["feats"][0].float(); O.append({"feats": [F.interpolate(x.T[None], size=len(p[3]["feats"][0]), mode="linear", align_corners=False)[0].T.contiguous()], "text": p[3]["text"]})
            for p, u, v in zip(B, a, loss(O)): ok[p[0], p[1], p[2]] = v - u
    out = []
    for n, c in enumerate(clips):
        run, G = None, []
        def put():
            if run: out.append({**sub(c["feats"], c["chars"][run[0]:run[1]], c["src"]), "gain": sum(G) / len(G), "face": c.get("face", 0)})
        for i, j in k.cuts(c["chars"]) + [(None, None)]:
            g = ok.get((n, i, j), 0)
            if g > .15 and run and run[1] == i: run[1] = j; G.append(g)
            else: put(); run, G = ([i, j], [g]) if g > .15 else (None, [])
    say(f"口と文が合っている部分: {sum(g > .15 for g in ok.values())}/{len(ok)}"); return out

def pair(code, name, exe, env, *a, each=1):
    """2枚のGPUで手分けして動かす。each = 1枚あたりの数"""
    import torch
    c = max(1, torch.cuda.device_count()); n = min(os.cpu_count(), c * each * (2 if torch.cuda.get_device_properties(0).total_memory > 20 * 2**30 else 1)); open(f"{W}/{name}.py", "w", encoding="utf-8").write(code)
    ps = [subprocess.Popen([exe, "-u", f"{W}/{name}.py", str(r), str(n), *a], env={**env, "KUCHI": W, "CUDA_VISIBLE_DEVICES": str(r % c)}) for r in range(n)]
    assert not any([p.wait() for p in ps]), name + " が止まりました"

def main():
    sh(f"{sys.executable} -m pip install -q openai-whisper einops linear-attention-transformer==0.19.1 uv"); sh(f"[ -d {W}/multivsr ] || git clone -q --depth 1 https://github.com/Sindhu-Hegde/multivsr {W}/multivsr")
    import torch; assert torch.cuda.is_available(), "GPUがありません"
    with tarfile.open(max(glob.glob(f"{INPUT}/**/kuchipaku_state.bin", recursive=True), key=os.path.getmtime)) as t: t.extractall(W, filter="data")
    C = f"{BASE}/collect"; R = list(csv.DictReader(open(f"{C}/clips.csv", encoding="utf-8")))
    for r in R:                                              # 前に会見から短く切ったぶんは、今回の場面に置きかえる
        if not r["source"].startswith("http"):
            for f in glob.glob(f"{BASE}/videos/{glob.escape(os.path.splitext(r['file'])[0])}.*"): os.remove(f)
    with open(f"{C}/clips.csv", "w", newline="", encoding="utf-8") as o: w = csv.DictWriter(o, R[0].keys()); w.writeheader(); w.writerows(r for r in R if r["source"].startswith("http"))
    src, cred, face = {}, {}, {}
    for f in glob.glob(f"{INPUT}/**/takes.bin", recursive=True):
        with tarfile.open(f) as t: t.extractall(W, filter="data")
        d = os.path.dirname(f); T = list(csv.DictReader(open(f"{d}/takes.csv", encoding="utf-8"))); src.update({r["file"]: r["source"] for r in T}); face.update({r["file"]: int(r["face"]) for r in T}); cred.update({r["file"]: r for r in csv.DictReader(open(f"{d}/credits.csv", encoding="utf-8"))})
    say("場面", len(glob.glob(TK + "/*.mp4")), "個 / 動画", len(set(src.values())), "本")
    if os.path.exists(f"{C}/credits.csv"): cred = {**{r["file"]: r for r in csv.DictReader(open(f"{C}/credits.csv", encoding="utf-8"))}, **cred}
    with open(f"{C}/credits.csv", "w", newline="", encoding="utf-8") as o: w = csv.DictWriter(o, list(next(iter(cred.values())).keys())); w.writeheader(); w.writerows(cred.values())
    for u, f in (("vtp-for-lip-reading/checkpoints/extended_train_data/feature_extractor.pth", "visual"), ("multivsr/model.pth", "reader")): sh(f"[ -f {W}/ckpt/{f}.pth ] || (wget -q -O {W}/x.part https://www.robots.ox.ac.uk/~vgg/research/{u} && mv {W}/x.part {W}/ckpt/{f}.pth)")
    V = f"{W}/kvenv"
    sh(f"{sys.executable} -m uv venv -q --clear --python 3.12 {V} && {sys.executable} -m uv pip install -q --python {V}/bin/python faster-whisper==1.2.1 'av<17' nvidia-cublas-cu12 'nvidia-cudnn-cu12==9.*'")
    nv = f"{V}/lib/python3.12/site-packages/nvidia"; env = {**os.environ, "LD_LIBRARY_PATH": f"{nv}/cublas/lib:{nv}/cudnn/lib:" + os.environ.get("LD_LIBRARY_PATH", "")}; env.pop("PYTHONPATH", None)
    sh(f"{V}/bin/python -c \"from faster_whisper import WhisperModel as M; M('large-v3-turbo', device='cpu', compute_type='int8')\"")          # 2つ同時に落とさないよう、先に1回
    pair(ASR, "asr", f"{V}/bin/python", env, TK); say("文字起こしが終わりました")
    cache = torch.load(f"{BASE}/cache/clips.pt", weights_only=False); names = {r["file"] for r in R if r["source"].startswith("http")}; cache["clips"] = {a: b for a, b in cache["clips"].items() if a[0] in names}; torch.save(cache, f"{BASE}/cache/clips.pt")
    pair(FEAT, "feat", sys.executable, dict(os.environ), TK, cache["framing"], each=2); say("口の特徴が終わりました")
    json.dump([src, sum(float(r["sec"]) for r in R if r["source"].startswith("http")) / 60, face], open(f"{W}/src.json", "w", encoding="utf-8"), ensure_ascii=False)
    try:                                                    # 学習のしかたは、始める時点でいちばん新しいもの（GitHub）を使う
        sh(f"rm -rf {W}/latest && git clone -q --depth 1 https://github.com/ryumakojima/kuchipaku {W}/latest")
        rd = lambda n: open(f"{W}/latest/colab/{n}", encoding="utf-8").read()
        open(f"{W}/train_run.py", "w", encoding="utf-8").write(rd("long.py").replace("__FILES__", repr({"kuchipaku.py": rd("kuchipaku.py")}), 1)); sh(f"{sys.executable} -u {W}/train_run.py train")
    except Exception as e: say("新しい学習のしかたでは失敗。元のもので学習します:", str(e)[:200]); train(*json.load(open(f"{W}/src.json", encoding="utf-8")))

def train(src, base_min, face={}):
    import torch
    sys.path.insert(0, W); import kuchipaku as k
    F = {}
    for f in glob.glob(f"{W}/feat*.pt"): F.update(torch.load(f, weights_only=False))
    clips = [{**sub(x, ch, src[f]), "face": face.get(f, 0)} for f, x in F.items() if os.path.exists(f"{TK}/{f[:-4]}.asr") for ch in segments(json.load(open(f"{TK}/{f[:-4]}.asr", encoding="utf-8")))]
    mins = lambda cs: sum(len(c["feats"][0]) for c in cs) / 25 / 60; say(f"使えそうな文 {len(clips)}個 {mins(clips):.0f}分")
    now = k.load_reader(f"{BASE}/model.pt"); clips = matched(now, clips); say(f"学習に使う {len(clips)}個 {mins(clips):.0f}分 / 動画 {len({c['src'] for c in clips})}本")
    m = k.load_reader(f"{W}/ckpt/reader.pth"); vis = k.load_visual(f"{W}/ckpt/visual.pth"); yt = [c for c in k.prepare(f"{BASE}/videos", f"{BASE}/cache", vis, m, others=k.load_others(f"{BASE}/collect/clips.csv")) if c["src"].startswith("http")]
    old = {g: round(k.score(now, x), 1) for g, x in k.groups_of(yt + clips)[1].items()}; say("いまページにあるモデル", old); del now, vis; torch.cuda.empty_cache()
    k.FR, k.MOST = int(os.environ.get("FR", 2400)), 24
    b, a = k.train(m, yt + clips, f"{BASE}/model.pt", epochs=int(os.environ.get("EPOCHS", 10)), lr=5e-5, patience=3, max_hours=float(os.environ.get("TRAIN_HOURS", 3.5)))
    torch.save([{**c, "feats": [x.clone() for x in c["feats"][:1]]} for c in clips], f"{os.environ.get('LONG', OUT)}/long.pt")
    R = {"at": int(time.time()), "target": 60, "minutes": round(mins(clips) + base_min, 1), "clips": len(clips) + len(yt), "finished": bool(a), "mode": "学習だけ", "blocked": False, "before": list(b.values())[0], "after": list(a.values())[0], "groups": {g: [b[g], a[g]] for g in b}, "old": old}
    json.dump(R, open(f"{OUT}/summary.json", "w")); shutil.copy(f"{BASE}/model.pt.txt", f"{OUT}/result.txt"); shutil.copy(f"{BASE}/collect/credits.csv", OUT)
    with tarfile.open(f"{W}/kuchipaku_state.bin", "w") as t: t.add(BASE, "data")
    shutil.move(f"{W}/kuchipaku_state.bin", f"{OUT}/kuchipaku_state.bin"); say("全部おわり", R)

if __name__ == "__main__": train(*json.load(open(f"{W}/src.json", encoding="utf-8"))) if sys.argv[1:] == ["train"] else main()
