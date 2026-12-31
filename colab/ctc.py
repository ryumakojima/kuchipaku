"""大型モデル（AVista）の目の部分だけを使い、口の形から「かな（音）」を直接読む学習。文章を作る部分は使わないので、決まり文句に逃げられない。
はじめに、もとのモデルが口を見ているかを「別の人の映像にすり替えたら悪くなるか」で確かめる。ページは変えない。結果は results/lab_ctc.txt"""
import glob, json, math, os, random, re, subprocess, sys, time
FILES = __FILES__
if not os.environ.get("NOSETUP"): subprocess.run(f"{sys.executable} -m pip install -q 'transformers==4.53.3' einops mediapipe python_speech_features librosa deepspeed sentencepiece pykakasi", shell=True, check=True)
exec(FILES["big.py"].split("def main():")[0].replace("FILES = __FILES__", ""))      # cer, cut, pieces, HOLD などを借りる
import pykakasi, torch, torch.nn as nn, torch.nn.functional as F
HLR = float(os.environ.get("HEAD_LR", 1e-3)); HEAD = int(os.environ.get("HEAD", 400)); PATIENCE = int(os.environ.get("PATIENCE", 6)); KK = pykakasi.kakasi()
ABC = [chr(i) for i in range(ord("ァ"), ord("ヶ") + 1)] + ["ー"]; NO = {c: i + 1 for i, c in enumerate(ABC)}      # 0 は「なし」
SMALL = str.maketrans("ヮヵヶヲヂヅ", "ワカケオジズ")
DIG = str.maketrans("0123456789０１２３４５６７８９", "〇一二三四五六七八九〇一二三四五六七八九")

def kana(t): return "".join(c for x in KK.convert(t.translate(DIG).replace("〇", "ゼロ").replace("%", "パーセント").replace("％", "パーセント")) for c in x["kana"].translate(SMALL) if c in NO)

def words(c, lo, hi):
    """学習用。単語の切れ目から切れ目まで。読みがなが途中で変わらないように"""
    ch = c["chars"]; st = [i for i, q in enumerate(ch) if q[3]] + [len(ch)]; out = []
    if len(st) < 2: return out
    for _ in range(max(1, round(len(ch) / 25))):
        i = random.randrange(len(st) - 1); n = random.randint(lo, hi); j = max((x for x in st[i + 1:] if x - st[i] <= n), default=st[i + 1]); out.append(cut(c, st[i], j))
    return out

def main():
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    D = [c for f in glob.glob(f"{INPUT}/**/mouth.pt", recursive=True) for c in torch.load(f, weights_only=False)]; dev = "cuda" if torch.cuda.is_available() else "cpu"
    p = AutoProcessor.from_pretrained(REPO, trust_remote_code=True); m = AutoModelForSpeechSeq2Seq.from_pretrained(REPO, trust_remote_code=True).float().to(dev); tk = p.tokenizer; bos, eos = (tk.convert_tokens_to_ids(x) for x in ("<s>", "</s>")); unk = tk.unk_token_id
    held = [c for c in D if c.get("held") or (c["kind"] == "talk" and HOLD.search(c["who"]))]; H = {id(c) for c in held}; tr = [c for c in D if id(c) not in H]; rnd = random.Random(0)
    def some(cs, n): q = [z for c in cs for z in pieces(c)]; rnd.shuffle(q); return q[:n]
    G = {"普段の話": some([c for c in held if c["kind"] == "talk"], 150), "会見など": some([c for c in held if c["kind"] == "press"], 60)}; G["学習した人"] = [z for c in random.Random(1).sample(tr, min(60, len(tr))) for z in pieces(c)[:1]]
    ok = lambda x: 0 < 2 * len(x["kana"]) <= len(x["video"])
    for q in G.values(): [x.update(kana=kana(x["text"])) for x in q]; q[:] = [x for x in q if ok(x)]
    say("学習", len(tr), "個", f"{sum(len(c['video']) for c in tr) / 1500:.0f}分 / 確認", {g: len(q) for g, q in G.items()})
    dt = torch.bfloat16; half = dev == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False); amp = lambda: torch.autocast(dev, dtype=dt, enabled=half)      # fp16 は nan になる
    def batch(xs, train):
        T = max(len(x["video"]) for x in xs); V = torch.zeros(len(xs), T, 1, 88, 88); M = torch.ones(len(xs), T, dtype=torch.bool)
        for i, x in enumerate(xs):
            v = x["video"].float().div(255)
            if train:
                if random.random() < .5: v = v.flip(2)
                v = (v * random.uniform(.8, 1.2) + random.uniform(-.1, .1)).clamp(0, 1); v = torch.roll(v, (random.randint(-5, 5), random.randint(-5, 5)), (1, 2))
                for _ in range(1 + len(v) // 50): w = random.randint(0, min(10, len(v) // 6)); s = random.randint(0, len(v) - w); v[s:s + w] = v.mean()
            V[i, :len(v), 0] = (v - .421) / .165; M[i, :len(v)] = False
        return V.to(dev), M.to(dev)
    fit = lambda v, n: torch.cat([v] * math.ceil(n / len(v)))[:n]                      # 別の人の映像を、同じ長さにそろえる
    def swapped(q): return [{**x, "video": fit(q[(i + len(q) // 2) % len(q)]["video"], len(x["video"]))} for i, x in enumerate(q)]
    # 1. もとのモデルは口を見ているか。正しい映像と、すり替えた映像で、正解の文のつきやすさを比べる
    def score(x):
        V, M = batch([x], False); y = [bos] + [i for i in tk(x["text"], add_special_tokens=False)["input_ids"] if i != unk] + [eos]; y = torch.tensor([y], device=dev)
        with torch.no_grad(), amp(): g = m(pixel_values=V, padding_mask=M, decoder_input_ids=y[:, :-1], use_cache=False).logits
        return F.cross_entropy(g[0].float(), y[0, 1:]).item()
    m.eval()
    for g, q in G.items():
        a, b = [score(x) for x in q], [score(x) for x in swapped(q)]
        if q: say(f"もとのモデル {g}: 正しい映像 {sum(a) / len(a):.3f} / すり替え {sum(b) / len(b):.3f} / 正しい方が良かった {100 * sum(x < y for x, y in zip(a, b)) / len(a):.0f}%")
    # 2. 目の部分に、かなを読む層を1枚だけ付けて学習
    E = m.avhubert; dim = E(pixel_values=batch(G["普段の話"][:1], False)[0], padding_mask=batch(G["普段の話"][:1], False)[1]).last_hidden_state.shape[-1]; head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(.1), nn.Linear(dim, len(ABC) + 1)).to(dev); del m; torch.cuda.empty_cache()
    def logp(xs, train):
        V, M = batch(xs, train)
        with amp(): h = E(pixel_values=V, padding_mask=M).last_hidden_state
        return head(h.float()).log_softmax(-1), (~M).sum(1)
    def loss_of(xs, train):
        z, n = logp(xs, train); y = [torch.tensor([NO[c] for c in x["kana"]]) for x in xs]; return F.ctc_loss(z.transpose(0, 1), torch.cat(y).to(dev), n, torch.tensor([len(q) for q in y], device=dev), zero_infinity=True)
    def read(xs):
        out = []
        for i in range(0, len(xs), 8):
            with torch.no_grad(): z, n = logp(xs[i:i + 8], False)
            for a, k in zip(z.argmax(-1).tolist(), n.tolist()): out.append("".join(ABC[c - 1] for j, c in enumerate(a[:k]) if c and (j == 0 or a[j - 1] != c)))
        return out
    rate = lambda q, r: 100 * sum(cer(x["kana"], y) for x, y in zip(q, r)) / max(1, sum(len(x["kana"]) for x in q))
    def pack(xs, most=32):
        out, cur = [], []
        for x in sorted(xs, key=lambda x: len(x["video"]) * random.uniform(.9, 1.1)):
            if cur and (len(cur) >= most or max(len(y["video"]) for y in cur + [x]) * (len(cur) + 1) > FRAMES): out.append(cur); cur = []
            cur.append(x)
        if cur: out.append(cur)
        random.shuffle(out); return out
    ps = [q for n, q in E.named_parameters() if "feature_extractor_audio" not in n]; hs = list(head.parameters()); opt = torch.optim.AdamW([{"params": ps, "lr": LR}, {"params": hs, "lr": HLR}], weight_decay=.01); base = [LR, HLR]
    t0 = time.time(); done = lambda: (time.time() - t0) / 3600 / HOURS; it = n = tot = ep = bad = 0; best = (9e9, None); K = {}
    def check():
        nonlocal best, bad
        E.eval(); head.eval(); r = {g: rate(q, read(q)) for g, q in G.items() if q}; s = rate(G["普段の話"], read(swapped(G["普段の話"]))); good = r["普段の話"] < best[0]; bad = 0 if good else bad + 1
        if good: best = (r["普段の話"], it); torch.save({"avhubert": slim(E.state_dict()), "head": head.state_dict(), "abc": ABC}, f"{OUT}/ctc.tmp"); os.replace(f"{OUT}/ctc.tmp", f"{OUT}/ctc.pt")
        say(f"  {ep}周目 {it}回 学習 {tot / max(1, n):.3f} かなの間違い", {g: f"{x:.1f}%" for g, x in r.items()}, f"/ すり替え {s:.1f}%", "← 最良" if good else ""); E.train(); head.train()
    old = [f for f in (f"{OUT}/ctc.pt", os.environ.get("RESUME", "")) if f and os.path.exists(f)]
    if old:                                                  # 続きから
        B = torch.load(old[0], weights_only=True); E.load_state_dict({a: q.float() for a, q in B["avhubert"].items()}); head.load_state_dict(B["head"]); say("前回の続きから"); it = HEAD
        def through(b):
            V, M = batch(b, False)
            with amp(): E(pixel_values=V, padding_mask=M)
        mend(E, through, pack([x for c in tr for x in words(c, 4, 40) if 8 <= len(x["video"]) <= 400])[:300]); check()
        if os.environ.get("ONLY_TEST"):
            E.eval(); head.eval()
            for g, q in G.items():
                for x, r in list(zip(q, read(q)))[:15]: print(f"{g} {x['text']} | 正解: {x['kana']} | 読み: {r}", flush=True)
            say("全部おわり"); return
    E.train(); head.train()
    while done() < 1 and bad < PATIENCE:
        ep += 1; hi = 14 if ep <= 2 else 40; X = []
        for x in (x for c in tr for x in words(c, 4, hi)):
            x["kana"] = K.get(x["text"]) or K.setdefault(x["text"], kana(x["text"]))
            if ok(x) and 8 <= len(x["video"]) <= 400: X.append(x)
        for b in pack(X):
            warm = it < HEAD; [q.requires_grad_(not warm) for q in ps] if it in (0, HEAD) else None      # はじめは、付けた層だけ
            l = loss_of(b, True); assert torch.isfinite(l), "損失が壊れました"; opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(ps + hs, 1.)
            f = .5 * (1 + math.cos(math.pi * min(1, done()))) + .02; opt.param_groups[0]["lr"] = 0 if warm else base[0] * f * min(1, (it - HEAD + 1) / 500); opt.param_groups[1]["lr"] = base[1] * f * min(1, (it + 1) / 100)
            opt.step(); it += 1; tot += l.item(); n += 1
            if it in (1, 100): say(f"  {it}回目 {(time.time() - t0) / it:.2f}秒/回 損失 {l.item():.2f}", f"{torch.cuda.max_memory_allocated() / 2**30:.1f}GB" if dev == "cuda" else "")
            if it % EVERY == 0: check(); tot = n = 0
            if done() >= 1 or bad >= PATIENCE: break
    if n: check()
    B = torch.load(f"{OUT}/ctc.pt", weights_only=True); E.load_state_dict({a: q.float() for a, q in B["avhubert"].items()}); head.load_state_dict(B["head"]); E.eval(); head.eval(); say("一番よかったのは", best[1], "回目", f"{best[0]:.1f}%")
    for g, q in G.items():
        for x, r in list(zip(q, read(q)))[:15]: print(f"{g} {x['text']} | 正解: {x['kana']} | 読み: {r}", flush=True)
    say("全部おわり")

if __name__ == "__main__": main()
