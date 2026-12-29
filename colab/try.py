"""学習のしかたを比べる。long.py が残した口の特徴（feat*.pt）と文字起こしを使う: python3 try.py [分] 設定名...
結果は /tmp/kuchi/try.txt"""
import copy, glob, json, os, random, sys, time
W = "/tmp/kuchi"; os.environ.setdefault("MULTIVSR", f"{W}/multivsr"); os.environ["KUCHI"] = W
R = f"{W}/repo/colab"; rd = lambda n: open(f"{R}/{n}", encoding="utf-8").read(); open(f"{W}/kuchipaku.py", "w", encoding="utf-8").write(rd("kuchipaku.py")); sys.path.insert(0, W)
open(f"{W}/longlib.py", "w", encoding="utf-8").write(rd("long.py").replace("__FILES__", "{}", 1))
import math, torch, kuchipaku as k, longlib as L
MIN = float(sys.argv[1]); names = sys.argv[2:]; B = L.BASE; T = open(f"{W}/try.txt", "a", encoding="utf-8")
def say(*a): t = " ".join(map(str, a)); print(t, flush=True); T.write(t + "\n"); T.flush()
if not os.path.exists(f"{W}/try_clips.pt"):
    src = json.load(open(f"{W}/src.json", encoding="utf-8"))[0] if os.path.exists(f"{W}/src.json") else {r["file"]: r["source"] for f in glob.glob(f"{W}/inp/**/takes.csv", recursive=True) for r in __import__("csv").DictReader(open(f, encoding="utf-8"))}
    F = {}
    for f in glob.glob(f"{W}/feat*.pt"): F.update(torch.load(f, weights_only=False))
    clips = [L.sub(x, ch, src[f]) for f, x in F.items() if os.path.exists(f"{L.TK}/{f[:-4]}.asr") for ch in L.segments(json.load(open(f"{L.TK}/{f[:-4]}.asr", encoding="utf-8")))]
    m = k.load_reader(f"{B}/model.pt"); clips = L.matched(m, clips); m0 = k.load_reader(f"{W}/ckpt/reader.pth")
    yt = [c for c in k.prepare(f"{B}/videos", f"{B}/cache", None, m0, others=k.load_others(f"{B}/collect/clips.csv")) if c["src"].startswith("http")]
    torch.save([yt, clips], f"{W}/try_clips.pt"); del m, m0; torch.cuda.empty_cache()
yt, clips = torch.load(f"{W}/try_clips.pt", weights_only=False); mins = lambda cs: sum(len(c["feats"][0]) for c in cs) / 25 / 60
tr, G = k.groups_of(yt + clips); say(time.strftime("%H:%M"), f"学習 {len(tr)}個 {mins(tr):.0f}分 / 確認", {g: len(x) for g, x in G.items()})
S0 = k.load_file(f"{W}/ckpt/reader.pth")["state_dict"]; k.FR, k.MOST = 2400, 24
def vl(m):
    m.eval()
    with torch.no_grad(): return [round(sum(k.loss_of(m, b, False).item() * len(b) for b in k.pack(x, shuffle=False)) / len(x), 3) for x in G.values()]
def err(m, beam=4):
    out = []
    for x in G.values(): out.append(round(100 * sum(k.cer(c["text"], (k.read(m, c["feats"][0], beam=beam, n=1) or [""])[0]) for c in x) / sum(len(c["text"]) for c in x), 1))
    return out
C = {"base": {}, "ema": {"ema": .999}, "yt3": {"ema": .999, "yt": 3}, "enc": {"ema": .999, "enc": 1}, "drop": {"ema": .999, "drop": .2}, "lr2": {"ema": .999, "lr": 2e-5}, "lr1e4": {"ema": .999, "lr": 1e-4}, "smooth": {"ema": .999, "smooth": .1}, "yt3enc": {"ema": .999, "yt": 3, "enc": 1}, "presshalf": {"ema": .999, "half": 1}}
for name in names:
    if name.endswith(".pt"): m = k.load_reader(name); say(name, "損失", vl(m), "誤り", err(m)); del m; torch.cuda.empty_cache(); continue
    c = C[name]; random.seed(0); torch.manual_seed(0); m = k.load_reader(f"{W}/ckpt/reader.pth"); lr = c.get("lr", 5e-5); k.SMOOTH = c.get("smooth", 0.0)
    if name == names[0] and not os.path.exists(f"{W}/try0"): say("元モデル 損失", vl(m), "誤り", err(m)); open(f"{W}/try0", "w").close()
    for q in m.modules():
        if isinstance(q, torch.nn.Dropout) and "drop" in c: q.p = c["drop"]
    for q in (m.tgt_embed, m.generator, *([m.decoder] if c.get("enc") else [])):
        for p in q.parameters(): p.requires_grad_(False)
    data = [x for x in tr if x["src"].startswith("http")] * c.get("yt", 1) + [x for x in tr if not x["src"].startswith("http")][::2 if c.get("half") else 1]
    ps = [p for p in m.parameters() if p.requires_grad]; de = {id(p) for p in m.decoder.parameters()}
    opt = torch.optim.AdamW([{"params": [p for p in ps if id(p) not in de]}, {"params": [p for p in ps if id(p) in de]}], lr=lr, weight_decay=.01); sc = torch.amp.GradScaler("cuda"); avg = [p.detach().clone() for p in ps] if c.get("ema") else None
    t0 = time.time(); it, ep, best = 0, 0, (9, None); done = lambda: (time.time() - t0) / 60 / MIN
    def swap():
        if avg:
            for i, p in enumerate(ps): p.data, avg[i] = avg[i], p.data
    while done() < 1:
        m.train(); tot = n = 0
        for b in k.pack([p for x in data for p in k.moving(x)]):
            f = min(1, (it + 1) / 200) * (.5 * (1 + math.cos(math.pi * min(1, done()))) + .02); it += 1
            for g, q in zip(opt.param_groups, (1, .4)): g["lr"] = lr * f * q
            l = k.loss_of(m, b, True); opt.zero_grad(set_to_none=True); sc.scale(l).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(ps, 1.); sc.step(opt); sc.update(); tot += l.item() * len(b); n += len(b)
            if avg: torch._foreach_lerp_(avg, [p.data for p in ps], 1 - min(c["ema"], (it + 1) / (it + 10)))
            if done() >= 1: break
        ep += 1; swap(); v = vl(m); s = sum(v)
        if s < best[0]: best = (s, [p.detach().cpu().clone() for p in ps])
        say(f"  {name} {ep}周目 {(time.time() - t0) / 60:.0f}分 学習 {tot / n:.3f} 確認 {v}"); swap()
    with torch.no_grad():
        for p, x in zip(ps, best[1]): p.copy_(x)
    say(f"★ {name} 損失 {vl(m)} 誤り {err(m)}"); del m, opt, avg, ps, best; torch.cuda.empty_cache()
