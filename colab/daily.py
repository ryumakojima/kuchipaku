"""YouTubeを使わず、会見を減らして、普段の話し方で学習する（KaggleのGPU）。ページは変えない。結果は results/lab_daily.txt
材料: colab/talk.py が切り出した場面（Wikimedia Commons） ＋ 前に切り出した会見（long.pt）
・会見は、1周で使う長さを普段の話と同じくらいまでにし、決まり文句が入る所はほとんど飛ばす
・確認は、学習に一度も出てこない人で行う。いまのページのモデルも同じ文で測る"""
import csv, glob, hashlib, json, math, os, random, re, shutil, subprocess, sys, tarfile, time
from collections import Counter, defaultdict
FILES = __FILES__; SLOT = "__SLOT__"; R_ = os.environ.get("REPO", "/tmp/repo")
if not os.path.exists(R_): subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/ryumakojima/kuchipaku", R_], check=True)
rd = lambda n: open(f"{R_}/colab/{n}", encoding="utf-8").read()
exec(compile(rd("long.py").rsplit('if __name__ == "__main__"', 1)[0].replace("__FILES__", repr({"kuchipaku.py": rd("kuchipaku.py")}), 1), "long.py", "exec"), globals())
STOCK = re.compile("と思い|と考えて|いただ|ございま|というふうに|していき|ております|お願い")
HOLD = re.compile("高木 豊|i☆Ris|崇城|Sojo|Harada|matvlive|マイナビ")      # この人たちは学習に使わず、確認だけに使う
HOURS_ = float(os.environ.get("TRAIN_HOURS", 3)); KEEP = .15                  # KEEP = 決まり文句が入る所を使う割合
mins = lambda cs: sum(len(c["feats"][0]) for c in cs) / 1500

def setup():
    sh(f"{sys.executable} -m pip install -q openai-whisper einops linear-attention-transformer==0.19.1 uv"); sh(f"[ -d {W}/multivsr ] || git clone -q --depth 1 https://github.com/Sindhu-Hegde/multivsr {W}/multivsr")
    for u, f in (("vtp-for-lip-reading/checkpoints/extended_train_data/feature_extractor.pth", "visual"), ("multivsr/model.pth", "reader")): sh(f"[ -f {W}/ckpt/{f}.pth ] || (wget -q -O {W}/x.part https://www.robots.ox.ac.uk/~vgg/research/{u} && mv {W}/x.part {W}/ckpt/{f}.pth)")

def hear():
    """場面を文字起こしする"""
    V = f"{W}/kvenv"
    sh(f"{sys.executable} -m uv venv -q --clear --python 3.12 {V} && {sys.executable} -m uv pip install -q --python {V}/bin/python faster-whisper==1.2.1 'av<17' nvidia-cublas-cu12 'nvidia-cudnn-cu12==9.*'")
    nv = f"{V}/lib/python3.12/site-packages/nvidia"; env = {**os.environ, "LD_LIBRARY_PATH": f"{nv}/cublas/lib:{nv}/cudnn/lib:" + os.environ.get("LD_LIBRARY_PATH", "")}; env.pop("PYTHONPATH", None)
    sh(f"{V}/bin/python -c \"from faster_whisper import WhisperModel as M; M('large-v3-turbo', device='cpu', compute_type='int8')\""); pair(ASR, "asr", f"{V}/bin/python", env, TK); say("文字起こしが終わりました")

def fit2(path, epoch, groups, minutes, lr=5e-5, ema=.999, name=""):
    """long.py の fit と同じ。1周ごとに epoch() が選んだ文で学習する"""
    import torch, kuchipaku as k
    random.seed(0); torch.manual_seed(0); m = k.load_reader(path)
    for q in (m.tgt_embed, m.generator):
        for p in q.parameters(): p.requires_grad_(False)
    ps = [p for p in m.parameters() if p.requires_grad]; de = {id(p) for p in m.decoder.parameters()}
    opt = torch.optim.AdamW([{"params": [p for p in ps if id(p) not in de]}, {"params": [p for p in ps if id(p) in de]}], lr=lr, weight_decay=.01); sc = torch.amp.GradScaler("cuda", enabled=k.DEV == "cuda"); avg = [p.detach().clone() for p in ps]
    t0 = time.time(); it = ep = bad = 0; best = (9e9, None); done = lambda: (time.time() - t0) / 60 / minutes; warm = 200 if minutes > 5 else 20
    def swap():
        for i, p in enumerate(ps): p.data, avg[i] = avg[i], p.data
    while done() < 1 and bad < 8:
        m.train(); tot = n = 0; P = [p for x in epoch() for p in k.moving(x)]; P = [p for p in P if "who" in p or not STOCK.search(p["text"]) or random.random() < KEEP]      # 普段の話の「お願いします」などは残す
        for b in k.pack(P):
            f = min(1, (it + 1) / warm) * (.5 * (1 + math.cos(math.pi * min(1, done()))) + .02); it += 1
            for g, q in zip(opt.param_groups, (1, .4)): g["lr"] = lr * f * q
            l = k.loss_of(m, b, True); opt.zero_grad(set_to_none=True); sc.scale(l).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(ps, 1.); sc.step(opt); sc.update(); tot += l.item() * len(b); n += len(b)
            torch._foreach_lerp_(avg, [p.data for p in ps], 1 - min(ema, (it + 1) / (it + 10)))
            if done() >= 1: break
        ep += 1; swap(); v = losses(m, groups); s = total(v); good = s < best[0]; bad = 0 if good else bad + 1
        if good: best = (s, {a: p.detach().half().cpu().clone() for a, p in m.named_parameters() if p.requires_grad})
        swap()
        if good or ep % 5 == 0: say(f"  {name} {ep}周目 {n}文 学習 {tot / max(1, n):.3f} 確認 {v}", "← 最良" if good else "")
    del m, opt, avg, ps; torch.cuda.empty_cache(); return best[1]

def main():
    if not os.environ.get("NOSETUP"): setup()
    sys.path.insert(0, W); import torch, kuchipaku as k
    src, who = {}, {}
    for f in glob.glob(f"{INPUT}/**/takes.csv", recursive=True):
        d = os.path.dirname(f)
        if not os.path.exists(f"{d}/credits.csv") or not os.path.exists(f"{d}/takes.bin"): continue
        with tarfile.open(f"{d}/takes.bin") as t: t.extractall(W, filter="data")
        src.update({r["file"]: r["source"] for r in csv.DictReader(open(f, encoding="utf-8"))}); who.update({r["file"]: r["author"] for r in csv.DictReader(open(f"{d}/credits.csv", encoding="utf-8"))})
    say("場面", len(src), "個 / 動画", len(set(src.values())), "本"); assert src, "切り出した場面がありません"
    S = [f for f in glob.glob(f"{INPUT}/**/kuchipaku_state.bin", recursive=True) if "kuchipaku-n" not in f]
    with tarfile.open(max(S, key=os.path.getmtime)) as t: t.extract("data/model.pt", W, filter="data")
    cur = k.load_reader(f"{BASE}/model.pt"); fr = k.FRAMING; say("切り出し方", fr)
    for f in glob.glob(f"{INPUT}/**/hear.bin", recursive=True):              # colab/hear.py が先に済ませた文字起こしと口の特徴
        with tarfile.open(f) as t: t.extractall(W, filter="data")
    left = [f for f in src if not os.path.exists(f"{TK}/{f[:-4]}.asr")]; say("文字起こしがまだの場面", len(left))
    if not SLOT.startswith(("choose", "colab")): [os.remove(f) for f in glob.glob(f"{W}/feat[0-9]*_*.pt")]      # GPUがあるときは、水増しつきで作り直す
    if not os.environ.get("NOSETUP") and not SLOT.startswith(("choose", "colab")):
        if left: hear()
        pair(FEAT, "feat", sys.executable, dict(os.environ), TK, fr, each=2); say("口の特徴が終わりました")
    F = {}; [F.update(torch.load(f, weights_only=False)) for f in glob.glob(f"{W}/feat*.pt")]
    num = {f: i for i, f in enumerate(sorted(F))}; name = sorted(F)
    talk = [{**sub([*x, torch.stack([torch.full((len(x[0]),), num[f]), torch.arange(len(x[0]))], 1).int()], ch, src[f]), "who": who.get(src[f], "?")} for f, x in F.items() if f in src and os.path.exists(f"{TK}/{f[:-4]}.asr") for ch in segments(json.load(open(f"{TK}/{f[:-4]}.asr", encoding="utf-8")))]; del F; a = mins(talk)
    by = {c["src"]: c["who"] for c in talk}; talk = [{**c, "feats": c["feats"][:-1], "who": by[c["src"]], "file": name[int(c["feats"][-1][0, 0])], "from": int(c["feats"][-1][0, 1])} for c in matched(cur, talk)]; say(f"普段の話: {a:.0f}分 → 口と合っている {mins(talk):.0f}分 / 動画 {len({c['src'] for c in talk})}本"); print("   人ごと（分）", {w[:16]: round(mins([c for c in talk if c["who"] == w])) for w in Counter(c["who"] for c in talk)}, flush=True)
    torch.save([{**c, "feats": c["feats"][:1]} for c in talk], f"{OUT}/talk.pt")
    if SLOT.startswith("choose"): return say("全部おわり（選ぶだけ）")
    press = [c for c in torch.load(glob.glob(f"{INPUT}/**/long.pt", recursive=True)[0], weights_only=False) if not c["src"].startswith("http")]; far = lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16) % 8 == 0      # 会見の確認用の人は、これまでと同じ
    cut = lambda cs: [p for c in cs for p in k.pieces(c)]; h = lambda c: hashlib.md5((c["src"] + c["text"]).encode()).hexdigest()
    held = sorted(cut([c for c in talk if HOLD.search(c["who"])]), key=h)[:150]; Y = [c for c in talk if not HOLD.search(c["who"])]; P = [c for c in press if not far(c["src"]) and c.get("gain", 9) >= .5]
    G = {"普段の話": held, "会見など": sorted(cut([c for c in press if far(c["src"])]), key=h)[:60]}; assert len(held) >= 20, f"確認用の文が足りません {len(held)}"
    say(f"学習: 普段の話 {mins(Y):.0f}分 / 会見など {mins(P):.0f}分 / 確認", {g: len(x) for g, x in G.items()})
    def some(cs, key, cap, most):
        """同じ人・同じ動画ばかりにならないように、cap 秒ずつ、全部で most 分まで選ぶ"""
        use, out, n = defaultdict(float), [], 0
        for x in random.sample(cs, len(cs)):
            s = len(x["feats"][0]) / 25
            if use[x[key]] > cap or n > most * 60: continue
            use[x[key]] += s; n += s; out.append(x)
        return out
    big = mins(Y); half = lambda: some(Y, "src", 180, 1e9) + some(P, "src", 60, big); none = lambda: some(Y, "src", 180, 1e9)
    def test(m, name):
        r = {g: [(p["text"], (k.read(m, p["feats"][0], beam=5, n=1) or [""])[0]) for p in x] for g, x in G.items()}
        say(f"== {name}", {g: f"間違い {100 * sum(k.cer(a, b) for a, b in q) / sum(len(a) for a, _ in q):.1f}% / 決まり文句 正解{100 * sum(bool(STOCK.search(a)) for a, _ in q) / len(q):.0f}% 読み{100 * sum(bool(STOCK.search(b)) for _, b in q) / len(q):.0f}% / 言っていないのに出た {100 * sum(bool(STOCK.search(b)) and not STOCK.search(a) for a, b in q) / len(q):.0f}%" for g, q in r.items()}); return r
    old = test(cur, "いまのページのモデル"); say("  損失", losses(cur, G)); del cur; torch.cuda.empty_cache()
    base = f"{W}/ckpt/reader.pth"; k.FR, k.MOST = int(os.environ.get("FR", 2400)), 24; H = HOURS_ * 60
    A = {"会見と半々": fit2(base, half, G, H * .55, name="会見と半々"), "会見なし": fit2(base, none, G, H * .45, name="会見なし")}
    m = k.load_reader(base); k.FRAMING = fr; D = dict(m.named_parameters()); best = (9e9, None); a, b = A
    def put(w):
        with torch.no_grad(): [D[n].copy_(sum(A[x][n].float().to(D[n].device) * q for x, q in w.items())) for n in A[a]]
    for w in ({a: 1}, {b: 1}, {a: .5, b: .5}):
        put(w); v = losses(m, G); say("混ぜる", w, v)
        if total(v) < best[0]: best = (total(v), w)
    put(best[1]); new = test(m, f"新しいモデル {best[1]}")
    for g in G:
        for (t, o), (_, n) in list(zip(old[g], new[g]))[:12]: print(f"{g} 正解: {t} | いま: {o} | 新: {n}", flush=True)
    torch.save({"state_dict": {n: p.detach().half().cpu() if p.is_floating_point() else p.cpu() for n, p in m.state_dict().items()}, "framing": fr}, f"{OUT}/daily.pt"); say("全部おわり")

if __name__ == "__main__": main()
