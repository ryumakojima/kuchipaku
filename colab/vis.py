"""口の形を数字に変える「目」（VTP）から、日本語の口で学習し直す（KaggleのGPU 2枚。Colabでも動く）
takes（切り出した場面）→ 文字起こし → 顔を160pxに切る → 目と読み取り部分を一緒に学習 → いまのモデルと比べる"""
import csv, glob, hashlib, json, math, os, random, shutil, subprocess, sys, tarfile, time
STAGE = "__STAGE__"      # e = 文字起こしと顔の切り出しだけ（結果は crops.bin）、v = 目と読み取り部分をまとめて学習、w = 文を書く部分（decoder）は固定して、目だけ／目と目のすぐ後ろだけを学習（GPU 1枚ずつ同時に）
FILES = __FILES__
if STAGE == "w": os.environ.setdefault("MIN", "170"); os.environ.setdefault("EVERY", "20")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"); os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
W = os.environ.setdefault("KUCHI", "/tmp/kuchi"); OUT = os.environ.setdefault("OUT", "/kaggle/working"); INPUT = os.environ.setdefault("INPUT", "/kaggle/input"); os.environ.setdefault("MULTIVSR", f"{W}/multivsr")
BASE, TK, CR = f"{W}/data", f"{W}/takes", f"{W}/crops"; T0 = float(os.environ.setdefault("VIS_T0", str(time.time())))
for d in (f"{W}/ckpt", OUT, TK, CR): os.makedirs(d, exist_ok=True)
for n, c in FILES.items(): open(f"{W}/{n}", "w", encoding="utf-8").write(c)
sys.path.insert(0, W); sh = lambda c: subprocess.run(c, shell=True, check=True); say = lambda *a: print(f"[{(time.time() - T0) / 60:.0f}分]", *a, flush=True)
FR = int(os.environ.get("FR", 520)); MIN = float(os.environ.get("MIN", 300)); EVERY = float(os.environ.get("EVERY", 25)); LIM_CROP = 3.4

CROP = r'''
import glob, hashlib, json, os, subprocess, sys, time
import numpy as np
W = os.environ["KUCHI"]; sys.path.insert(0, W); import kuchipaku as k
r, n, lst, fr, lim = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], float(sys.argv[5]); L = json.load(open(lst)); t0 = time.time(); out = {}
for i, f in enumerate(L[r::n]):
    if time.time() - t0 > lim * 3600: print("時間なので、ここまで", r, i, flush=True); break
    o = f"{W}/crops/{os.path.splitext(os.path.basename(f))[0]}.mp4"
    try:
        g = f
        if not f.startswith(W + "/takes/"): g = f"{W}/v{r}.mp4"; k.to_25fps(f, g)
        tr = k.face_track(g)
        if len(tr) < 25 or np.isnan(tr).any(): continue
        p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "160x160", "-r", "25", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p", o], stdin=subprocess.PIPE); m = 0
        for x, t in zip(k.frames_of(g), tr): p.stdin.write(k.crop_face(x, *t, fr).tobytes()); m += 1
        p.stdin.close(); p.wait(); out[os.path.basename(f)] = m
    except Exception as e: print(f, str(e)[-200:])
    if i % 500 == 0: print("顔の切り出し", r, i, f"{(time.time() - t0) / 60:.0f}分", flush=True)
json.dump(out, open(f"{W}/crop{r}.json", "w"))
'''

def frames(file, a, b):
    """切った顔 (b-a,160,160,3)"""
    import cv2, numpy as np
    cap = cv2.VideoCapture(f"{CR}/{os.path.splitext(file)[0]}.mp4"); out = []
    for i in range(b):
        if i < a: cap.grab(); continue
        ok, f = cap.read()
        if not ok: break
        out.append(f[:, :, ::-1])
    cap.release(); return np.stack(out) if out else np.zeros((1, 160, 160, 3), np.uint8)

def warp(X, rnd):
    """構図・明るさ・ぼけ・左右を変える（スマホの写りのちがいに強くする）"""
    import cv2, numpy as np
    s = int(96 * rnd.uniform(.9, 1.12)); x, y = (80 - s // 2 + rnd.randint(-7, 7) for _ in "xy"); g, c = rnd.uniform(.7, 1.3), rnd.uniform(.8, 1.2); low = rnd.choice([0, 0, 0, 40, 56, 72]); flip = rnd.random() < .5; out = []
    for f in X:
        f = f[max(0, y):y + s, max(0, x):x + s]
        if low: f = cv2.resize(f, (low, low), interpolation=cv2.INTER_AREA)
        f = cv2.resize(f, (96, 96), interpolation=cv2.INTER_LINEAR); out.append(f[:, ::-1] if flip else f)
    X = np.stack(out).astype(np.float32); return np.clip((X - 110) * c + 110 * g, 0, 255).astype(np.uint8)

class Data:
    def __init__(s, batches, seed): s.b, s.seed = batches, seed
    def __len__(s): return len(s.b)
    def __getitem__(s, i):
        import cv2, numpy as np
        cv2.setNumThreads(1); rnd = random.Random(s.seed * 100003 + i); X = []
        for p in s.b[i]: t = p["feats"][0]; X.append(warp(frames(p["file"], int(t[0]), int(t[-1]) + 1), rnd))
        T = max(map(len, X)); Z = np.zeros((len(X), T, 96, 96, 3), np.uint8)
        for z, x in zip(Z, X): z[:len(x)] = x
        return Z, [len(x) for x in X], [p["text"] for p in s.b[i]]

def build():
    import torch, torch.nn as nn, torch.nn.functional as F, kuchipaku as k
    class Net(nn.Module):
        """映像 → 目 → 読み取り → 損失"""
        def __init__(s, vis, m): super().__init__(); s.vis, s.m = vis, m
        def forward(s, X, lens, Y, train=True):
            x = X.float().div_(255).permute(0, 4, 1, 2, 3); T = x.shape[2]; M = (torch.arange(T, device=x.device)[None] < lens[:, None])[:, None]
            with k.amp(): f = s.vis(x, M)
            f, xs = f.float(), []
            for z, l in zip(f, lens.tolist()):
                z = z[:l]
                if train:
                    n = max(8, int(l * random.uniform(.85, 1.2))); z = F.interpolate(z.T[None], size=n, mode="linear", align_corners=False)[0].T; keep = torch.ones(n, 1, device=z.device)
                    for _ in range(2): w = random.randint(0, min(8, n // 6)); q = random.randint(0, n - w); keep[q:q + w] = 0
                    z = z * keep
                xs.append(z)
            S = nn.utils.rnn.pad_sequence(xs, batch_first=True); K = (torch.arange(S.shape[1], device=S.device)[None] < torch.tensor([len(z) for z in xs], device=S.device)[:, None])[:, None].long()
            inp = Y[:, :-1].clamp(min=0); o = Y[:, 1:].clone(); o[:, :len(k.PROMPT) - 1] = -100; tm = (Y[:, None, :-1] != -100) & k._dl.subsequent_mask(inp.shape[1]).to(Y.device)
            with k.amp(): g = s.m(S, inp, K, tm.long())
            return F.cross_entropy(g.float(), o.reshape(-1), ignore_index=-100)
    return Net

def labels(texts, dev):
    import torch, kuchipaku as k
    y = [torch.tensor(k.PROMPT + k.tok.encode(k.spell(t)) + [k.EOT]) for t in texts]; return torch.nn.utils.rnn.pad_sequence(y, batch_first=True, padding_value=-100).to(dev)

def epoch(tr, ok, rnd, cap=90):
    """1周ぶん: YouTubeは3倍、会見などは1本90秒まで"""
    import kuchipaku as k
    use, now = {}, []
    for x in rnd.sample(tr, len(tr)):
        if x["src"].startswith("http"): now += [x] * 3; continue
        if use.get(x["src"], 0) > cap: continue
        use[x["src"]] = use.get(x["src"], 0) + len(x["feats"][0]) / 25; now.append(x)
    return [p for x in now for p in k.moving(x) if ok(p)]

def put(vis, m, Z, A=None, q=1.):
    """学習した重み Z を入れる。A（元の重み）があれば、q の割合で混ぜる"""
    import torch
    P = {**{"vis." + a: p for a, p in vis.named_parameters()}, **{"m." + a: p for a, p in m.named_parameters()}}
    with torch.no_grad(): [P[a].copy_(z.to(P[a]) if A is None else (A[a] * (1 - q) + z.float() * q).to(P[a])) for a, z in Z.items()]

def loop(rank, n, port):
    """目と読み取り部分を一緒に学習する（GPU 1枚につき1つ動く）"""
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("GPU") or str(rank); os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    import gc, torch, torch.distributed as D, torch.nn as nn, kuchipaku as k, longlib as L
    cuda = torch.cuda.is_available(); dev = "cuda" if cuda else "cpu"; torch.manual_seed(0); TAG, PARTS = os.environ.get("TAG", ""), os.environ.get("PARTS", "ved"); say = lambda *a: print(f"[{(time.time() - T0) / 60:.0f}分]", TAG, *a, flush=True)
    if n > 1: D.init_process_group("nccl" if cuda else "gloo", rank=rank, world_size=n)
    tr, G, text = torch.load(f"{W}/clips_v.pt", weights_only=False); ok = lambda p: p["src"].startswith("http") or p["text"] in text.get(p["src"], p["text"])
    vis = k.load_visual(f"{W}/vis0.pth"); m = k.load_reader(f"{BASE}/model.pt")
    for q in (m.tgt_embed, m.generator, *([] if "d" in PARTS else [m.decoder]), *([] if "e" in PARTS else [m.encoder, m.src_embed] if hasattr(m, "src_embed") else [m.encoder])):
        for p in q.parameters(): p.requires_grad_(False)
    if os.path.exists(f"{W}/last_v.pt{TAG}"):                                     # 途中で止まったときの続き
        Z = torch.load(f"{W}/last_v.pt{TAG}", weights_only=False); put(vis, m, Z)
    net = build()(vis, m); ps = [p for p in net.parameters() if p.requires_grad]; names = [a for a, p in net.named_parameters() if p.requires_grad]; now_ = lambda: {a: p.detach().half().cpu() for a, p in zip(names, ps)}; de = {id(p) for p in m.decoder.parameters()}; vi = {id(p) for p in vis.parameters()}
    base = (5e-5, 2e-5, 1e-5); opt = torch.optim.AdamW([{"params": [p for p in ps if id(p) in vi]}, {"params": [p for p in ps if id(p) not in vi and id(p) not in de]}, {"params": [p for p in ps if id(p) in de]}], lr=1e-5, weight_decay=.01)
    def mode():
        net.train()
        for q in vis.modules():
            if isinstance(q, nn.BatchNorm3d): q.eval()                      # 平均・分散は元のまま使う
    size = FR
    while cuda:                                                             # GPUに載る量を、先に試して決める
        try:
            hold = torch.empty(int(3.6 * 2**30), dtype=torch.uint8, device=dev); t = size // 5; mode(); l = net(torch.zeros(5, t, 96, 96, 3, dtype=torch.uint8, device=dev), torch.full((5,), t, device=dev), labels(["あ" * 20] * 5, dev)); l.backward(); break
        except torch.cuda.OutOfMemoryError: size = int(size * .8)
        l = hold = None; net.zero_grad(set_to_none=True); gc.collect(); torch.cuda.empty_cache(); assert size > 60, "GPUに載りません"      # 例外の外で片づけないと、メモリが返ってこない
    if cuda: l = hold = None; net.zero_grad(set_to_none=True); torch.cuda.empty_cache()
    run = nn.parallel.DistributedDataParallel(net, device_ids=[0] if cuda else None) if n > 1 else net; sc = torch.amp.GradScaler("cuda", enabled=cuda, init_scale=2.**12); avg = [p.detach().clone() for p in ps]
    def swap():
        for i, p in enumerate(ps): p.data, avg[i] = avg[i], p.data
    def both(x):
        t = torch.tensor(float(x), device=dev)
        if n > 1: D.broadcast(t, 0)
        return t.item()
    V = {g: [(k_, frames(p["file"], int(p["feats"][0][0]), int(p["feats"][0][-1]) + 1)[:, 32:128, 32:128]) for k_, p in enumerate(ps_)] for g, ps_ in G.items()} if rank == 0 else {}
    def losses():
        net.eval(); out = []
        with torch.no_grad():
            for g, fr in V.items():
                e = 0
                for i, x in fr: e += net(torch.from_numpy(x.copy())[None].to(dev), torch.tensor([len(x)], device=dev), labels([G[g][i]["text"]], dev), False).item()
                out.append(round(e / len(fr), 4))
        return out
    size = torch.tensor(size, device=dev)
    if n > 1: D.all_reduce(size, D.ReduceOp.MIN)
    size = int(size * .92); best = 9e9
    if rank == 0:
        say("1回に載せる量", size, "コマ × GPU", n)
        open(f"{W}/size{TAG}", "w").write(str(size)); v = losses(); best = L.total(v); say("はじめ", v)
        if os.path.exists(f"{W}/best_v.txt{TAG}"): best = float(open(f"{W}/best_v.txt{TAG}").read())
        else: torch.save(now_(), f"{W}/best_v.pt{TAG}")
    t0 = time.time(); it = ep = 0; last = t0; go = 1; tot = cnt = 0; bad = 0
    while go:
        rnd = random.Random(ep); random.seed(ep); B = k.pack([p for p in epoch(tr, ok, rnd) if len(p["feats"][0]) <= size], size, 24); B = B[:len(B) // n * n][rank::n]; random.seed(ep * 7 + rank); ep += 1
        mode()
        for X, lens, texts in torch.utils.data.DataLoader(Data(B, ep), batch_size=None, shuffle=False, num_workers=int(os.environ.get("NW", 2)), prefetch_factor=4 if int(os.environ.get("NW", 2)) else None):
            if it % 10 == 0: d = both((time.time() - t0) / 60 / MIN)
            f = min(1, (it + 1) / 300) * (.5 * (1 + math.cos(math.pi * min(1, d))) + .02); it += 1
            for g, b in zip(opt.param_groups, base): g["lr"] = b * f
            l = run(torch.as_tensor(X).to(dev, non_blocking=True), torch.as_tensor(lens).to(dev), labels(texts, dev)); opt.zero_grad(set_to_none=True); sc.scale(l).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(ps, 1.); sc.step(opt); sc.update(); tot += l.item(); cnt += 1
            torch._foreach_lerp_(avg, [p.data for p in ps], 1 - min(.999, (it + 1) / (it + 10)))
            if it % 10 == 0 and both(time.time() - last > EVERY * 60 or d >= 1):
                if rank == 0:
                    swap(); v = losses(); s = L.total(v); bad = 0 if s < best else bad + 1
                    open(f"{W}/moved{TAG}", "w").write(str(it)); H = now_(); torch.save(H, f"{W}/last_v.pt{TAG}")
                    if s < best: best = s; torch.save(H, f"{W}/best_v.pt{TAG}"); open(f"{W}/best_v.txt{TAG}", "w").write(str(s))
                    swap(); say(f"{it}回 {ep}周目 学習 {tot / cnt:.3f} 確認 {v}", "← 最良" if not bad else "", f"{torch.cuda.max_memory_reserved() / 2**30:.1f}GB" if cuda else "")
                tot = cnt = 0; last = time.time(); mode(); go = both(d < 1 and bad < 5)
                if not go: break
    if n > 1: D.barrier(); D.destroy_process_group()

def ready():
    sh(f"{sys.executable} -m pip install -q openai-whisper einops linear-attention-transformer==0.19.1 uv"); sh(f"[ -d {W}/multivsr ] || git clone -q --depth 1 https://github.com/Sindhu-Hegde/multivsr {W}/multivsr")
    import torch; assert torch.cuda.device_count(), "GPUがありません"
    S = glob.glob(f"{INPUT}/**/kuchipaku_state.bin", recursive=True); S = [f for f in S if "kuchipaku-n" not in f] or S       # いまページにあるモデルの続きから
    with tarfile.open(max(S, key=os.path.getmtime)) as t: t.extractall(W, filter="data")
    for u, f in (("vtp-for-lip-reading/checkpoints/extended_train_data/feature_extractor.pth", "visual"), ("multivsr/model.pth", "reader")): sh(f"[ -f {W}/ckpt/{f}.pth ] || (wget -q -O {W}/x.part https://www.robots.ox.ac.uk/~vgg/research/{u} && mv {W}/x.part {W}/ckpt/{f}.pth)")
    shutil.copy(f"{BASE}/visual.pth" if os.path.exists(f"{BASE}/visual.pth") else f"{W}/ckpt/visual.pth", f"{W}/vis0.pth")
    open(f"{W}/longlib.py", "w", encoding="utf-8").write(open(f"{W}/long.py", encoding="utf-8").read().replace("__FILES__", "{}", 1))

def prep():
    """文字起こしと、顔の切り出しを同時に進めて、まとめて残す"""
    ready(); import threading, torch, longlib as L, kuchipaku as k
    src = {}
    for f in glob.glob(f"{INPUT}/**/takes.bin", recursive=True):
        with tarfile.open(f) as t: t.extractall(W, filter="data")
        src.update({r["file"]: r["source"] for r in csv.DictReader(open(os.path.dirname(f) + "/takes.csv", encoding="utf-8"))})
    json.dump(src, open(f"{W}/src_v.json", "w", encoding="utf-8"), ensure_ascii=False); cache = torch.load(f"{BASE}/cache/clips.pt", weights_only=False); names = {a[0] for a in cache["clips"]}
    yt = [f for f in glob.glob(f"{BASE}/videos/*") if os.path.basename(f) in names]; J = yt + sorted(glob.glob(TK + "/*.mp4"), key=lambda f: hashlib.md5(f.encode()).hexdigest()); json.dump(J, open(f"{W}/crop_list.json", "w")); say("場面", len(J) - len(yt), "個 / YouTube", len(yt), "本 / 動画", len(set(src.values())), "本"); assert yt, "YouTubeの動画がありません"
    V = f"{W}/kvenv"; sh(f"{sys.executable} -m uv venv -q --clear --python 3.12 {V} && {sys.executable} -m uv pip install -q --python {V}/bin/python faster-whisper==1.2.1 'av<17' nvidia-cublas-cu12 'nvidia-cudnn-cu12==9.*'")
    nv = f"{V}/lib/python3.12/site-packages/nvidia"; env = {**os.environ, "LD_LIBRARY_PATH": f"{nv}/cublas/lib:{nv}/cudnn/lib:" + os.environ.get("LD_LIBRARY_PATH", "")}; env.pop("PYTHONPATH", None)
    sh(f"env -u PYTHONPATH {V}/bin/python -c \"from faster_whisper import WhisperModel as M; M('large-v3-turbo', device='cpu', compute_type='int8')\""); k.detector(); bad = []
    def go(*a, **q):
        try: L.pair(*a, **q); say(a[1], "おわり")
        except BaseException as e: bad.append(repr(e))
    T = [threading.Thread(target=go, args=(L.ASR, "asr", f"{V}/bin/python", env, TK)), threading.Thread(target=go, args=(CROP, "cropper", sys.executable, dict(os.environ), f"{W}/crop_list.json", cache["framing"], str(LIM_CROP)), kwargs={"each": 2})]; [t.start() for t in T]; [t.join() for t in T]; assert not bad, bad
    with tarfile.open(f"{OUT}/crops.bin", "w") as t:
        t.add(CR, "crops"); t.add(f"{W}/src_v.json", "src_v.json")
        for f in glob.glob(f"{W}/crop[0-9]*.json") + glob.glob(f"{TK}/*.asr"): t.add(f, os.path.relpath(f, W))
    say("全部おわり", len(glob.glob(f"{CR}/*.mp4")), "個", f"{os.path.getsize(f'{OUT}/crops.bin') / 2**30:.1f}GB")

def main():
    ready()
    for f in glob.glob(f"{INPUT}/**/crops.bin", recursive=True):
        with tarfile.open(f) as t: t.extractall(W, filter="data")
    say("顔", len(glob.glob(f"{CR}/*.mp4")), "個"); train()

def train():
    import torch
    import kuchipaku as k, longlib as L
    src = json.load(open(f"{W}/src_v.json", encoding="utf-8")); N = {}; [N.update(json.load(open(f))) for f in glob.glob(f"{W}/crop[0-9]*.json")]; cache = torch.load(f"{BASE}/cache/clips.pt", weights_only=False); k.FRAMING = cache["framing"]
    who = k.load_others(f"{BASE}/collect/clips.csv"); yt = []
    for a, cs in cache["clips"].items():
        if a[0] in N and len(cs) == 1 and abs(len(cs[0]["feats"][0]) - N[a[0]]) <= 2: yt.append({"feats": [torch.arange(min(N[a[0]], len(cs[0]["feats"][0])))], "text": cs[0]["text"], "chars": cs[0].get("chars"), "src": who.get(a[0], a[0]), "file": a[0], "key": a})
    P = [{**L.sub([torch.arange(N[f])], ch, src[f]), "file": f} for f in src if f in N and os.path.exists(f"{TK}/{f[:-4]}.asr") for ch in L.segments(json.load(open(f"{TK}/{f[:-4]}.asr", encoding="utf-8")))]
    text = {}
    for f in glob.glob(f"{INPUT}/**/long.pt", recursive=True):              # 大きい学習のときに「口と文が合っている」とわかった文だけを使う
        for c in torch.load(f, weights_only=False): text.setdefault(c["src"], []).append(c["text"])
    text = {a: "|".join(b) for a, b in text.items()}; mins = lambda cs: sum(len(c["feats"][0]) for c in cs) / 1500
    tr, G = k.groups_of(yt + P); G = {g: [p for p in ps if p["src"].startswith("http") or p["text"] in text.get(p["src"], p["text"])] for g, ps in G.items()}; say(f"YouTube {mins(yt):.0f}分 / 会見など {mins(P):.0f}分 / 学習 {mins(tr):.0f}分 / 確認", {g: len(x) for g, x in G.items()}); assert mins(yt) > float(os.environ.get("NEED", 5)), "YouTubeの文がありません"
    torch.save([tr, G, text], f"{W}/clips_v.pt"); n = max(1, torch.cuda.device_count()); os.environ["PYTHONUNBUFFERED"] = "1"
    open(f"{W}/vis_run.py", "w", encoding="utf-8").write(open(f"{W}/vis.py", encoding="utf-8").read().replace("__FILES__", "{}", 1))
    def go(tag, parts, gpus, port):                                        # メモリが足りずに止まったら、1回に載せる量を減らして続きから
        left, fr_, t0, n = MIN, FR, time.time(), len(gpus)
        for turn in range(5):
            run = [subprocess.Popen([sys.executable, "-u", f"{W}/vis_run.py", "loop", str(i), str(n)], env={**os.environ, "FR": str(fr_), "MIN": str(left), "PORT": str(port + turn), "TAG": tag, "PARTS": parts, "GPU": str(gpus[i])}) for i in range(n)]
            while any(p.poll() is None for p in run):                      # 片方が止まったら、もう片方も止める
                if any(p.poll() for p in run): [p.kill() for p in run if p.poll() is None]
                time.sleep(3)
            if all(p.returncode == 0 for p in run): break
            left = MIN - (time.time() - t0) / 60; now = int(open(f"{W}/size{tag}").read()) if os.path.exists(f"{W}/size{tag}") else fr_; fr_ = int(now * .75); say(tag, "学習が止まりました。1回に載せる量を減らして、続きから", fr_, f"残り{left:.0f}分")
            if left < MIN * .07: break
    import threading
    RUN = [("目だけ", "v", [0], 29511), ("目とすぐ後ろ", "ve", [n - 1], 29531)] if STAGE == "w" else [("", "ved", list(range(n)), 29511)]
    if STAGE == "w" and n == 1: [go(*x) for x in RUN]
    else: T = [threading.Thread(target=go, args=x) for x in RUN]; [t.start() for t in T]; [t.join() for t in T]
    tags = [x[0] for x in RUN if os.path.exists(f"{W}/moved{x[0]}")]; assert tags, "目の学習が進みませんでした"
    # ---- いまのモデルと比べる。間をとった重みも試す
    fr = {g: [frames(p["file"], int(p["feats"][0][0]), int(p["feats"][0][-1]) + 1) for p in ps] for g, ps in G.items()}
    vis, m = k.load_visual(f"{W}/vis0.pth"), k.load_reader(f"{BASE}/model.pt"); A = {**{"vis." + a: p.detach().float().cpu().clone() for a, p in vis.named_parameters()}, **{"m." + a: p.detach().float().cpu().clone() for a, p in m.named_parameters()}}
    def test(): vis.eval(); return {g: [{"feats": [k.features(vis, x).half()], "text": p["text"], "src": p["src"]} for x, p in zip(fr[g], G[g])] for g in G}
    C = test(); old = {g: round(k.score(m, c), 1) for g, c in C.items()}; v0 = L.losses(m, C); say("いまのモデル", v0, old); best = (L.total(v0), 0, None)
    for f in dict.fromkeys(f"{x}_v.pt{t}" for t in tags for x in ("best", "last")):
        Z = torch.load(f"{W}/{f}", weights_only=False)
        if all(torch.equal(A[a].half(), z) for a, z in list(Z.items())[:40]): continue      # 学習前のまま
        for q in (.25, .5, .75, 1):
            put(vis, m, Z, A, q); C = test(); v = L.losses(m, C); say(f"新しい重み {f} {q:.2f}", v, {g: round(k.score(m, c), 1) for g, c in C.items()} if q in (.5, 1) else "")
            if L.total(v) < best[0]: best = (L.total(v), q, f)
        put(vis, m, {a: A[a] for a in Z})
    if best[2]: put(vis, m, torch.load(f"{W}/{best[2]}", weights_only=False), A, best[1])
    C = test(); a = {g: k.score(m, c) for g, c in C.items()}; say("結果", best, a)
    t = "文字誤り率  " + "、".join(f"{g}: {old[g]:.1f}% → {a[g]:.1f}%" for g in G) + f"（目から学習し直し。{best[2]} 混ぜ方 {best[1]}）\n"
    for c in [c for g in C.values() for c in g[:8]]: t += f"\n正解: {c['text']}\n読み: {(k.read(m, c['feats'][0], n=1) or ['(なし)'])[0]}\n"
    open(f"{BASE}/model.pt.txt", "w", encoding="utf-8").write(t); print(t, flush=True); half = lambda s: {n: p.detach().half().cpu() if p.is_floating_point() else p.cpu() for n, p in s.items()}
    torch.save({"state_dict": half(m.state_dict()), "framing": k.FRAMING}, f"{BASE}/model.pt"); torch.save({"state_dict": {"face_encoder." + n: p for n, p in half(vis.state_dict()).items()}}, f"{BASE}/visual.pth")
    for c in yt:                                                            # YouTubeの文の特徴も、新しい目で作り直す（自分用の学習などで使う）
        x = frames(c["file"], 0, len(c["feats"][0])); r = random.Random(0); cache["clips"][c["key"]][0]["feats"] = [k.features(vis, x).half()] + [k.features(vis, x, flip=q % 2 == 1, dx=r.randint(-6, 6), dy=r.randint(-6, 6), gain=r.uniform(.75, 1.25)).half() for q in range(1, 4)]
    keep = {c["key"] for c in yt}; cache["clips"] = {a_: b for a_, b in cache["clips"].items() if a_ in keep}; torch.save(cache, f"{BASE}/cache/clips.pt")
    R = {"at": int(time.time()), "target": 60, "minutes": round(mins(yt + P), 1), "clips": len(yt) + len(P), "finished": True, "mode": "学習だけ", "blocked": False, "before": list(old.values())[0], "after": list(a.values())[0], "groups": {g: [old[g], a[g]] for g in G}, "old": old, "mix": best[1], "loss": [L.total(v0), best[0]]}
    json.dump(R, open(f"{OUT}/summary.json", "w")); shutil.copy(f"{BASE}/model.pt.txt", f"{OUT}/result.txt"); shutil.copy(f"{BASE}/collect/credits.csv", OUT)
    with tarfile.open(f"{OUT}/kuchipaku_state.bin", "w") as t: t.add(BASE, "data")
    say("全部おわり", R)

if __name__ == "__main__":
    if sys.argv[1:2] == ["loop"]: loop(int(sys.argv[2]), int(sys.argv[3]), int(os.environ.get("PORT", 29511)))
    elif sys.argv[1:] == ["train"]: train()
    else: prep() if STAGE == "e" else main()
