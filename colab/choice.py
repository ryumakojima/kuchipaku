"""「一覧から選ぶ」のが当たるように、読み取り部分を学習し直す（KaggleのGPU。目は変えない）
ふつうの学習（正しい文を書く）に加えて、同じくらいの長さのほかの文やチャットの文より、言った文の点が高くなるように直接学習する"""
import gc, glob, hashlib, json, math, os, random, shutil, subprocess, sys, tarfile, threading, time
FILES = __FILES__
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"); os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
W = os.environ.setdefault("KUCHI", "/tmp/kuchi"); OUT = os.environ.setdefault("OUT", "/kaggle/working"); INPUT = os.environ.setdefault("INPUT", "/kaggle/input"); os.environ.setdefault("MULTIVSR", f"{W}/multivsr"); BASE = f"{W}/data"; T0 = float(os.environ.setdefault("VIS_T0", str(time.time())))
os.makedirs(W, exist_ok=True); sys.path.insert(0, W); sh = lambda c: subprocess.run(c, shell=True, check=True); TAG = os.environ.get("TAG", ""); say = lambda *a: print(f"[{(time.time() - T0) / 60:.0f}分]", TAG, *a, flush=True)
for n, c in FILES.items(): open(f"{W}/{n}", "w", encoding="utf-8").write(c)
MIN = float(os.environ.get("MIN", 110)); EVERY = float(os.environ.get("EVERY", 12)); A = .85      # A = 出やすさを引く強さ（ページと同じ）
SET = {"強": dict(lr=1e-5, w=.3, n=16), "弱": dict(lr=4e-6, w=.3, n=16)}
# 口を見ないときの点（出やすさ）は、学習前のモデルで計算したものに固定する。学習中のモデルで計算すると、そこを下げて点をかせぐだけになって壊れた（12/30）

def load():
    import torch, kuchipaku as k
    who = k.load_others(f"{BASE}/collect/clips.csv"); cache = torch.load(f"{BASE}/cache/clips.pt", weights_only=False); k.FRAMING = cache["framing"]; yt = [{**c, "src": who[a[0]]} for a, cs in cache["clips"].items() if who.get(a[0], "").startswith("http") for c in cs]
    press = torch.load(glob.glob(f"{INPUT}/**/long.pt", recursive=True)[0], weights_only=False); tr, G = k.groups_of(yt + press)
    return tr, G, [k.clean(t) for t in open(f"{W}/phrases.txt", encoding="utf-8").read().split() if t], cache

def part(c, n, rnd):
    """n文字くらいの文を切り出す。時刻がある会見の文は単語の切れ目で、YouTubeの文ははじめか終わりから長さの割合で"""
    import kuchipaku as k
    ch, f = c.get("chars"), c["feats"]; L = len(c["text"])
    if ch:
        h = [i for i, x in enumerate(ch) if x[3]] + [len(ch)]; i = rnd.choice(h[:-1]); e = [j for j in h if j > i and abs(j - i - n) <= 2]
        return k.crop(c, i, rnd.choice(e)) if e else None
    if L <= n + 2: return c
    T = len(f[0]); m = round(T * n / L) + 3; return {**c, "text": c["text"][:n], "feats": [x[:m] for x in f]} if rnd.random() < .6 else {**c, "text": c["text"][-n:], "feats": [x[-m:] for x in f]}

def points(m, X, M, texts, k, grad):
    """映像 X のそれぞれと、文 texts のすべての組み合わせの点（対数の確率）→ [映像の数, 文の数]"""
    import torch, torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    I = [k.PROMPT + k.tok.encode(k.spell(t)) + [k.EOT] for t in texts]; L = max(map(len, I)); Y = torch.full((len(I), L), -100); n0 = len(k.PROMPT) - 1
    for y, i in zip(Y, I): y[:len(i)] = torch.tensor(i)
    Y = Y.to(k.DEV); inp, o = Y[:, :-1].clamp(min=0), Y[:, 1:].clone(); o[:, :n0] = -100; tm = ((Y[:, None, :-1] != -100) & k._dl.subsequent_mask(L - 1).to(k.DEV)).long()
    with k.amp(): e, mk = m.encode(X, M)
    out, C = [], 2 if grad else 3                                          # 学習では、記憶をおさえるため映像2本ぶんずつ計算し直す
    def nll(h, y): return F.cross_entropy(m.generator.proj(h).float(), y, reduction="none")
    for a in range(0, len(X), C):
        b, J = len(X[a:a + C]), len(I)
        def dec(e1, k1): return m.decoder(m.tgt_embed(inp).repeat(len(e1), 1, 1), e1.repeat_interleave(len(inp), 0), k1.repeat_interleave(len(inp), 0), tm.repeat(len(e1), 1, 1))      # あとで計算し直すので、外の a や b は使わない
        with k.amp(): h = checkpoint(dec, e[a:a + C], mk[a:a + C], use_reentrant=False) if grad else dec(e[a:a + C], mk[a:a + C])
        y = o.repeat(b, 1); on = y != -100; h, y = h[on], y[on]; l = [checkpoint(nll, h[q:q + 1500], y[q:q + 1500], use_reentrant=False) if grad else nll(h[q:q + 1500], y[q:q + 1500]) for q in range(0, len(h), 1500)]
        who = torch.arange(b * J, device=y.device)[:, None].expand(-1, L - 1)[on]; out.append(-torch.zeros(b * J, device=y.device).index_add(0, who, torch.cat(l)).view(b, J))
    light(m); return torch.cat(out)

def light(m):
    """元モデルは注意の重みを覚えたままにするので、消して記憶を空ける"""
    for q in m.modules():
        if getattr(q, "attn", None) is not None and not hasattr(q.attn, "parameters"): q.attn = None

def test_set(G, chat):
    """確認: YouTubeの人の短い文・ふつうの文、会見の人の短い文。それぞれ、ほかの文とチャットの文の中から選ぶ"""
    import kuchipaku as k
    rnd = random.Random(7); yt = [p for c in G[list(G)[0]] for p in ([c] if "chars" not in c or not c["chars"] else k.pieces(c))]; pr = [p for g in list(G)[1:] for p in G[g]]; T = {"YT短": [q for c in yt if (q := part(c, rnd.randint(5, 8), rnd))][:115], "YT": yt[:115], "会見短": [q for c in pr if (q := part(c, rnd.randint(5, 8), rnd) if c.get("chars") else c)][:60]}
    return {g: (x, list(dict.fromkeys([c["text"] for c in x] + rnd.sample(chat, 60)))) for g, x in T.items() if x}

BLANK = {}
def blank(base, mid, texts, k):
    import torch
    with torch.no_grad(): return points(base, mid[None].expand(1, 45, -1).to(k.DEV), torch.ones(1, 1, 45, dtype=torch.long, device=k.DEV), texts, k, False)[0]

def exam(m, T, base, mid, k):
    import torch, torch.nn.functional as F
    m.eval(); out = {}
    with torch.no_grad():
        for g, (x, texts) in T.items():
            pr = BLANK.setdefault(g, blank(base, mid, texts, k)) if g not in BLANK else BLANK[g]; ok = e = 0.
            for a in range(0, len(x), 8):
                X, M, _ = k.batchify(x[a:a + 8], False); s = points(m, X, M, texts, k, False) - A * pr; y = torch.tensor([texts.index(c["text"]) for c in x[a:a + 8]], device=s.device); e += F.cross_entropy(s, y, reduction="sum").item(); ok += (s.argmax(1) == y).sum().item()
            out[g] = (round(e / len(x), 4), round(100 * ok / len(x), 1))
    return out

def total(v, ce): return sum(e * (.3 if g.startswith("会見") else 1) for g, (e, _) in v.items()) + ce
def ce_of(m, G, k):
    import torch
    m.eval(); x = G[list(G)[0]][:115]
    with torch.no_grad(): return round(sum(k.loss_of(m, [c], False).item() for c in x) / len(x), 4)

def loop():
    import torch, torch.nn as nn, torch.nn.functional as F, kuchipaku as k
    S = dict(SET[TAG]); tr, G, chat, _ = load(); T = test_set(G, chat); rnd = random.Random(1); random.seed(1); torch.manual_seed(1); m = k.load_reader(f"{BASE}/model.pt"); mid = torch.cat([c["feats"][0].float() for c in rnd.sample(tr, min(60, len(tr)))]).mean(0); base = k.load_reader(f"{BASE}/model.pt").eval()
    for q in (m.tgt_embed, m.generator):
        for p in q.parameters(): p.requires_grad_(False)
    names = [a for a, p in m.named_parameters() if p.requires_grad]; ps = [p for p in m.parameters() if p.requires_grad]; opt = torch.optim.AdamW(ps, lr=S["lr"], weight_decay=.01); sc = torch.amp.GradScaler("cuda", enabled=k.DEV == "cuda", init_scale=2.**10); avg = [p.detach().clone() for p in ps]
    Y = [c for c in tr if c["src"].startswith("http")]; by = {}; [by.setdefault(c["src"], []).append(c) for c in tr if not c["src"].startswith("http") and c.get("gain", 9) >= .5]; V = list(by); near = {n: [t for t in chat if abs(len(t) - n) <= 2] or chat for n in range(3, 22)}; say("学習", len(Y), "文 / 会見など", sum(map(len, by.values())), "文", len(V), "本 / 確認", {g: (len(x), len(t)) for g, (x, t) in T.items()})
    v, c0 = exam(m, T, base, mid, k), ce_of(m, G, k); best = total(v, c0); say("はじめ", v, c0); t0 = last = time.time(); it = 0; tot = [0, 0, 0, 0]; bad = 0; d = 0
    def swap():
        for i, p in enumerate(ps): p.data, avg[i] = avg[i], p.data
    while d < 1 and bad < 5:
        n = rnd.choice([4, 5, 6, 7, 8, 9, 11, 13, 16]); b = []; m.train()
        while len(b) < S["n"]:
            c = rnd.choice(Y) if Y and rnd.random() < .25 or not V else rnd.choice(by[rnd.choice(V)]); q = part(c, n if rnd.random() < .85 else rnd.randint(4, 18), rnd)
            if q and len(q["feats"][0]) >= 10 and len(q["text"]) >= 2 and q["text"] not in {x["text"] for x in b}: b.append(q)
        texts = [q["text"] for q in b]; texts += [t for t in rnd.sample(near[n], min(12, len(near[n]))) if t not in texts]; X, M, _ = k.batchify(b, True); B = len(b); y = torch.arange(B, device=k.DEV)
        try:
            pr = blank(base, mid, texts, k)
            s = points(m, X, M, texts, k, True); size = torch.tensor([len(k.tok.encode(k.spell(t))) + 1 for t in texts[:B]], device=s.device); l0 = -(s[y, y].sum() / size.sum()); l1 = F.cross_entropy(s - A * pr, y); l2 = F.cross_entropy(s[:, :B].T, y); l = l0 + S["w"] * (l1 + l2)
            f = min(1, (it + 1) / 200) * (.5 * (1 + math.cos(math.pi * min(1, d))) + .02); it += 1; opt.param_groups[0]["lr"] = S["lr"] * f
            opt.zero_grad(set_to_none=True); sc.scale(l).backward(); full = False
        except torch.cuda.OutOfMemoryError: full = True
        if full:                                               # 載りきらなかったら、1回の文を減らして続ける
            s = l = l0 = l1 = l2 = X = None; opt.zero_grad(set_to_none=True); gc.collect(); torch.cuda.empty_cache(); S["n"] -= 2; say("1回の文を減らす", S["n"]); assert S["n"] >= 4; continue
        sc.unscale_(opt); nn.utils.clip_grad_norm_(ps, 1.); sc.step(opt); sc.update(); torch._foreach_lerp_(avg, [p.data for p in ps], 1 - min(.998, (it + 1) / (it + 10)))
        tot = [a + b_ for a, b_ in zip(tot, (l0.item(), l1.item(), l2.item(), 1))]; d = (time.time() - t0) / 60 / MIN
        if time.time() - last > EVERY * 60 or d >= 1:
            s = l = l0 = l1 = l2 = X = pr = None; opt.zero_grad(set_to_none=True); light(m); torch.cuda.empty_cache(); swap(); v, ce = exam(m, T, base, mid, k), ce_of(m, G, k); light(m); torch.cuda.empty_cache(); s_ = total(v, ce); good = s_ < best; bad = 0 if good else bad + 1; H = {a: p.detach().half().cpu() for a, p in zip(names, ps)}; torch.save(H, f"{W}/last_{TAG}.pt")
            if good: best = s_; torch.save(H, f"{W}/best_{TAG}.pt")
            swap(); say(f"{it}回 学習 書く{tot[0] / tot[3]:.3f} 選ぶ{tot[1] / tot[3]:.3f} 映像{tot[2] / tot[3]:.3f} 確認", v, ce, "← 最良" if good else "", f"{torch.cuda.max_memory_reserved() / 2**30:.1f}GB" if k.DEV == "cuda" else ""); tot = [0, 0, 0, 0]; last = time.time()

def main():
    sh(f"{sys.executable} -m pip install -q openai-whisper einops linear-attention-transformer==0.19.1"); sh(f"[ -d {W}/multivsr ] || git clone -q --depth 1 https://github.com/Sindhu-Hegde/multivsr {W}/multivsr")
    with tarfile.open(max([f for f in glob.glob(f"{INPUT}/**/kuchipaku_state.bin", recursive=True) if "kuchipaku-n" not in f], key=os.path.getmtime)) as t: t.extractall(W, filter="data")
    import torch
    n = torch.cuda.device_count(); open(f"{W}/choice_run.py", "w", encoding="utf-8").write(open(f"{W}/choice.py", encoding="utf-8").read().replace("__FILES__", "{}", 1)); go = lambda i, t: subprocess.run([sys.executable, "-u", f"{W}/choice_run.py", "loop"], env={**os.environ, "TAG": t, "CUDA_VISIBLE_DEVICES": str(i)})
    if n > 1: Q = [threading.Thread(target=go, args=(i % n, t)) for i, t in enumerate(SET)]; [q.start() for q in Q]; [q.join() for q in Q]
    else: [go(0, t) for t in SET]
    F_ = [f for t in SET for x in ("best", "last") if os.path.exists(f := f"{W}/{x}_{t}.pt")]; assert F_, "学習が進みませんでした"
    import kuchipaku as k
    tr, G, chat, cache = load(); T = test_set(G, chat); mid = torch.cat([c["feats"][0].float() for c in random.Random(1).sample(tr, min(60, len(tr)))]).mean(0); m, base = k.load_reader(f"{BASE}/model.pt"), k.load_reader(f"{BASE}/model.pt").eval(); P = dict(m.named_parameters()); O = {a: p.detach().float().cpu().clone() for a, p in P.items()}
    old = {g: round(k.score(m, c), 1) for g, c in G.items()}; v0 = exam(m, T, base, mid, k); c0 = ce_of(m, G, k); say("いまのモデル", v0, c0, old); y = list(G)[0]; best = (total(v0, c0), None, 0, old, v0)
    def put(Z, q):
        with torch.no_grad(): [P[a].copy_(O[a] * (1 - q) + z.float() * q) for a, z in Z.items()]
    for f in F_:
        Z = torch.load(f, weights_only=False)
        for q in (.35, .65, 1):
            put(Z, q); v, c = exam(m, T, base, mid, k), ce_of(m, G, k); a = {g: round(k.score(m, x), 1) for g, x in G.items()}; say(os.path.basename(f), q, v, c, a)
            if total(v, c) < best[0] and a[y] <= old[y] + .3: best = (total(v, c), f, q, a, v)
    if best[1]: put(torch.load(best[1], weights_only=False), best[2])
    else: put(O, 1)
    a = best[3]; say("一番よいもの", best[1:]); t = "文字誤り率  " + "、".join(f"{g}: {old[g]:.1f}% → {a[g]:.1f}%" for g in G) + f"\n一覧から選ぶ（損失, 当たり%）: {v0} → {best[4]}\n"
    for c in [c for g in G.values() for c in g[:8]]: t += f"\n正解: {c['text']}\n読み: {(k.read(m, c['feats'][0], n=1) or ['(なし)'])[0]}\n"
    open(f"{BASE}/model.pt.txt", "w", encoding="utf-8").write(t); print(t, flush=True); torch.save({"state_dict": {n: p.detach().half().cpu() if p.is_floating_point() else p.cpu() for n, p in m.state_dict().items()}, "framing": k.FRAMING}, f"{BASE}/model.pt")
    mins = sum(len(c["feats"][0]) for c in tr) / 1500; R = {"at": int(time.time()), "target": 60, "minutes": round(mins, 1), "clips": len(tr), "finished": True, "mode": "学習だけ", "blocked": False, "before": old[y], "after": a[y], "groups": {g: [old[g], a[g]] for g in G}, "old": old, "mix": best[2], "choice": [v0, best[4]]}
    json.dump(R, open(f"{OUT}/summary.json", "w"), ensure_ascii=False); shutil.copy(f"{BASE}/model.pt.txt", f"{OUT}/result.txt"); shutil.copy(f"{BASE}/collect/credits.csv", OUT)
    with tarfile.open(f"{OUT}/kuchipaku_state.bin", "w") as t: t.add(BASE, "data")
    say("全部おわり", R)

if __name__ == "__main__": loop() if sys.argv[1:] == ["loop"] else main()
