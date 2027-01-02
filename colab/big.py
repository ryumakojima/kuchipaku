"""日本語の大型モデル（enactic/avista-large、4.8億）を、口の映像だけで学習し直す（KaggleかColabのGPU）。ページは変えない。結果は results/lab_big.txt
材料は colab/mouth.py の mouth.pt。確認は、学習に出てこない人で行う（daily.py と同じ人）"""
import glob, json, math, os, random, re, subprocess, sys, time
FILES = __FILES__
INPUT = os.environ.get("INPUT", "/kaggle/input"); OUT = os.environ.get("OUT", "/kaggle/working"); T0 = time.time(); say = lambda *a: print(f"[{(time.time() - T0) / 60:.0f}分]", *a, flush=True)
REPO = os.environ.get("MODEL", "enactic/avista-large"); HOURS = float(os.environ.get("TRAIN_HOURS", 9)); LR = float(os.environ.get("LR", 3e-5)); FRAMES = int(os.environ.get("FRAMES", 700)); EVERY = int(os.environ.get("EVERY", 1000)); STOP = int(os.environ.get("PATIENCE", 8))
STOCK = re.compile("と思い|と考えて|いただ|ございま|というふうに|していき|ております|お願い"); HOLD = re.compile("高木 豊|i☆Ris|崇城|Sojo|Harada|matvlive|マイナビ")

def cer(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1): p, d[j] = d[j], min(d[j] + 1, d[j-1] + 1, p + (x != y))
    return d[-1]

def cut(c, i, j):
    q = c["chars"][i:j]; a, b = max(0, int(q[0][1] * 25) - 3), min(len(c["video"]), math.ceil(q[-1][2] * 25) + 3); return {"video": c["video"][a:b], "text": "".join(x[0] for x in q)}

def pieces(c, n=20):
    """確認用。20文字くらいずつ、単語の切れ目で分ける"""
    ch, i, out = c["chars"], 0, []
    while i < len(ch):
        j = min(len(ch), i + n)
        while i + 8 < j < len(ch) and not ch[j][3]: j -= 1
        if j - i >= 4: out.append(cut(c, i, j))
        i = j
    return [p for p in out if len(p["video"]) >= 10]

def moving(c):
    """学習用。毎回ちがう場所と長さで切り出す"""
    ch, out = c["chars"], []; st = [i for i, q in enumerate(ch) if q[3]] + [len(ch)]      # 単語の切れ目から切れ目まで。読みがなが途中で変わらないように
    if len(st) < 2: return out
    for _ in range(max(1, round(len(ch) / 25))):
        n = random.choice([5, 8, 12, 16, 20, 30, 40]); i = random.randrange(len(st) - 1); j = max((x for x in st[i + 1:] if x - st[i] <= n), default=st[i + 1])
        if j - st[i] >= 2: out.append(cut(c, st[i], j))
    return [p for p in out if 10 <= len(p["video"]) <= 400]

ABC = [chr(i) for i in range(ord("ァ"), ord("ヶ") + 1)] + ["ー"]; NO = {c: i + 1 for i, c in enumerate(ABC)}; SMALL = str.maketrans("ヮヵヶヲヂヅ", "ワカケオジズ"); DIG = str.maketrans("0123456789０１２３４５６７８９", "〇一二三四五六七八九〇一二三四五六七八九"); KANA = {}

def reading(t):
    """文 → かな（数字の番号の列）"""
    if t not in KANA:
        import pykakasi
        k = globals().setdefault("KK", pykakasi.kakasi()); KANA[t] = [NO[c] for x in k.convert(t.translate(DIG).replace("〇", "ゼロ").replace("%", "パーセント").replace("％", "パーセント")) for c in x["kana"].translate(SMALL) if c in NO]
    return KANA[t]

def even(tr, most=60):
    """1周ぶんの材料。普段の話は1人（1チャンネル）60分まで、会見は普段の話と同じ量まで"""
    random.shuffle(tr); use, talk, press = {}, [], []; size = lambda cs: sum(len(c["video"]) for c in cs)
    for c in tr:
        if c["kind"] != "talk": continue
        if use.get(c["who"], 0) < most * 1500: use[c["who"]] = use.get(c["who"], 0) + len(c["video"]); talk.append(c)
    n = 0
    for c in tr:
        if c["kind"] != "talk" and n < size(talk): n += len(c["video"]); press.append(c)
    return talk + press

def slim(sd):
    """小さくして保存する。半分の精度に入りきらない大きな値（6万5千以上）があるものは、そのまま。前は無限大になり、読み直すと目の入り口が0になっていた"""
    return {a: (q.detach().half() if q.is_floating_point() and q.abs().max() < 6e4 else q.detach()).cpu() for a, q in sd.items()}

def mend(net, run, batches):
    """保存で壊れた BatchNorm の平均とばらつきを、学習用の映像から計算し直す。run(b) は net に b を通す"""
    import torch
    bn = [(n, x) for n, x in net.named_modules() if isinstance(x, torch.nn.modules.batchnorm._BatchNorm) and not (torch.isfinite(x.running_var).all() and torch.isfinite(x.running_mean).all())]; rest = [n for n, q in net.named_parameters() if not torch.isfinite(q).all()]
    say("壊れていた BatchNorm", len(bn), [n for n, _ in bn][:6], "/ 壊れた重み", rest[:5])
    if not bn: return
    net.eval(); old = [x.momentum for _, x in bn]
    for _, x in bn: x.reset_running_stats(); x.momentum = None; x.train()
    with torch.no_grad(): [run(b) for b in batches]
    for (_, x), o in zip(bn, old): x.momentum = o; x.eval()
    say("直した", len(batches), "回分", "大きい値", f"{max(float(x.running_var.max()) for _, x in bn):.3g}")

def fit(cs, most=450):
    """Kaggleのメモリにおさまるように、会見だけのファイルは most 分までにする（確認用は全部残す）"""
    if any(c["kind"] == "talk" for c in cs): return cs
    random.shuffle(cs); n, out = 0, []
    for c in cs:
        if c.get("held") or n < most * 1500: out.append(c); n += len(c["video"])
    return out

def main():
    if not os.environ.get("NOSETUP"): subprocess.run(f"{sys.executable} -m pip install -q 'transformers==4.53.3' einops mediapipe python_speech_features librosa deepspeed sentencepiece pykakasi", shell=True, check=True)
    import torch, torch.nn.functional as F
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    D = [c for f in glob.glob(f"{INPUT}/**/mouth.pt", recursive=True) for c in fit(torch.load(f, weights_only=False))]; dev = "cuda" if torch.cuda.is_available() else "cpu"
    p = AutoProcessor.from_pretrained(REPO, trust_remote_code=True); m = AutoModelForSpeechSeq2Seq.from_pretrained(REPO, trust_remote_code=True).float().to(dev); tk = p.tokenizer; bos, eos, pad = (tk.convert_tokens_to_ids(x) for x in ("<s>", "</s>", "<pad>")); unk = tk.unk_token_id
    say(REPO, f"{sum(q.numel() for q in m.parameters()) / 1e6:.0f}M", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "", "番号", bos, eos, pad, unk)
    held = [c for c in D if c.get("held") or (c["kind"] == "talk" and HOLD.search(c["who"]))]; H = {id(c) for c in held}; tr = [c for c in D if id(c) not in H]; mins = lambda cs: sum(len(c["video"]) for c in cs) / 1500; rnd = random.Random(0)
    def some(cs, n): q = [z for c in cs for z in pieces(c)]; rnd.shuffle(q); return q[:n]
    G = {"普段の話": some([c for c in held if c["kind"] == "talk"], 150), "会見など": some([c for c in held if c["kind"] == "press"], 60)}; say(f"学習: 普段の話 {mins([c for c in tr if c['kind'] == 'talk']):.0f}分 / 会見 {mins([c for c in tr if c['kind'] == 'press']):.0f}分 / 確認", {g: len(x) for g, x in G.items()}); assert tr and G["普段の話"]
    ids = lambda t: [i for i in tk(t, add_special_tokens=False)["input_ids"] if i != unk]
    def tempo(x):
        """話す速さを少し変える"""
        n = len(x["video"]); k = max(10, round(n * random.uniform(.85, 1.15))); return {**x, "video": x["video"][torch.linspace(0, n - 1, k).round().long()]}
    def batch(xs, train):
        T = max(len(x["video"]) for x in xs); V = torch.zeros(len(xs), T, 1, 88, 88); M = torch.ones(len(xs), T, dtype=torch.bool); Y = [[bos] + ids(x["text"]) + [eos] for x in xs]; L = max(map(len, Y)); Z = torch.full((len(xs), L), pad)
        for i, x in enumerate(xs):
            v = x["video"].float().div(255)
            if train:
                if random.random() < .5: v = v.flip(2)
                v = (v * random.uniform(.8, 1.2) + random.uniform(-.1, .1)).clamp(0, 1); dx, dy = random.randint(-5, 5), random.randint(-5, 5); v = torch.roll(v, (dy, dx), (1, 2)); mean = v.mean()
                for _ in range(1 + len(v) // 50): w = random.randint(0, min(10, len(v) // 6)); s = random.randint(0, len(v) - w); v[s:s + w] = mean
                if random.random() < .5: h, w = random.randint(10, 30), random.randint(10, 30); y, z = random.randint(0, 88 - h), random.randint(0, 88 - w); v[:, y:y + h, z:z + w] = mean      # 一部をかくす
            V[i, :len(v), 0] = (v - .421) / .165; M[i, :len(v)] = False; Z[i, :len(Y[i])] = torch.tensor(Y[i])
        return V.to(dev), M.to(dev), Z.to(dev)
    DT = [None]; amp = lambda: torch.autocast(dev, dtype=DT[0] or torch.bfloat16, enabled=DT[0] is not None)      # 計算の細かさ。下の choose_dt が決める
    eye = m.avhubert.feature_extractor_video; eye0 = eye.forward; EYE32 = [False]
    def eye32(x, *a, **k):
        """目の入り口（ResNet）は値が6万5千を超えるので、fp16 のときはここだけ普通の精度で計算する（KaggleのT4は bf16 が使えない）"""
        if not EYE32[0]: return eye0(x, *a, **k)
        with torch.autocast(dev, enabled=False): return eye0(x.float(), *a, **k)
    eye.forward = eye32
    def loss_of(xs, train):
        V, M, Z = batch(xs, train)
        with amp(): e = m.avhubert(pixel_values=V, padding_mask=M); g = m(encoder_outputs=e, padding_mask=M, decoder_input_ids=Z[:, :-1], decoder_attention_mask=(Z[:, :-1] != pad).long(), use_cache=False).logits
        l = F.cross_entropy(g.float().transpose(1, 2), Z[:, 1:], ignore_index=pad, label_smoothing=.1 if train else 0.)
        if not train or head is None: return l
        y = [reading(x["text"]) for x in xs]; z = head(e.last_hidden_state.float()).log_softmax(-1); c = F.ctc_loss(z.transpose(0, 1), torch.tensor([a for q in y for a in q], device=dev), (~M).sum(1), torch.tensor([len(q) for q in y], device=dev), zero_infinity=True); ctc.append(c.item()); return .7 * l + .3 * c
    head, ctc = None, []                                     # かなを読む層。学習のときだけ使い、目の部分が口をよく見るようにする
    def pack(xs, most=24):
        out, cur = [], []
        for x in sorted(xs, key=lambda x: len(x["video"]) * random.uniform(.9, 1.1)):
            if cur and (len(cur) >= most or max(len(y["video"]) for y in cur + [x]) * (len(cur) + 1) > FRAMES): out.append(cur); cur = []
            cur.append(x)
        if cur: out.append(cur)
        random.shuffle(out); return out
    def losses():
        m.eval(); r = []
        with torch.no_grad():
            for x in G.values(): r.append(round(sum(loss_of([z], False).item() for z in x) / max(1, len(x)), 3))
        return r
    def choose_dt():
        """実物のモデルで、細かさごとの損失を比べる。ふつうの精度(32)と同じ答えになる、軽いものを使う。32でも壊れるなら、場所を出してすぐ止める（前に、最初から nan のまま学習したことがある）"""
        m.eval(); xs = [z for x in G.values() for z in x[:5]]
        def one(dt):
            DT[0] = dt
            with torch.no_grad(): return [loss_of([z], False).item() for z in xs]
        full = one(None); say("計算の確認 32:", [round(x, 2) for x in full])
        if not all(map(math.isfinite, full)):
            say("壊れた値を持つ重み", [n for n, q in list(m.named_parameters()) + list(m.named_buffers()) if q.is_floating_point() and not torch.isfinite(q).all()][:10]); seen = []; hs = [h.register_forward_hook(lambda mo, i, o, n=n: seen.append(n) if torch.is_tensor(o) and not torch.isfinite(o).all() else None) for n, h in m.named_modules()]
            one(None); [h.remove() for h in hs]; say("最初に壊れた場所", seen[:8]); raise SystemExit("ふつうの精度でも計算が壊れています")
        pick = None
        for name, dt, e32 in (("bf16", torch.bfloat16, False), ("fp16", torch.float16, False), ("fp16（目の入り口だけ32）", torch.float16, True)) if dev == "cuda" else ():
            if pick is not None: break
            EYE32[0] = e32
            if dt == torch.bfloat16 and not torch.cuda.is_bf16_supported(including_emulation=False): continue
            v = one(dt); ok = all(math.isfinite(a) and abs(a - b) < .1 + .05 * b for a, b in zip(v, full)); say(f"計算の確認 {name}:", [round(x, 2) for x in v], "使える" if ok else "使えない")
            if ok and pick is None: pick = dt
        EYE32[0] = EYE32[0] and pick is not None; DT[0] = pick; say("使う細かさ", pick or "32")
    def read(x):
        V, M, _ = batch([x], False)
        with torch.no_grad(), amp(): e = m.avhubert(pixel_values=V, padding_mask=M); o = m.generate(input_values=torch.zeros(1, V.shape[1], 104, device=dev), padding_mask=M, encoder_outputs=e, num_beams=5, max_new_tokens=50)
        return re.sub(r"[、。,.!?！？「」\s]+", "", tk.decode(o[0], skip_special_tokens=True))
    def quick():
        """速い読み方での、文字の間違い"""
        m.eval(); r = []
        for x in G.values():
            q = sorted(x, key=lambda z: len(z["video"])); e_ = n_ = 0
            for i in range(0, len(q), 10):
                V, M, _ = batch(q[i:i + 10], False)
                with torch.no_grad(), amp(): e = m.avhubert(pixel_values=V, padding_mask=M); o = m.generate(input_values=torch.zeros(len(V), V.shape[1], 104, device=dev), padding_mask=M, encoder_outputs=e, num_beams=1, do_sample=False, max_new_tokens=40)
                for z, a in zip(q[i:i + 10], o): e_ += min(cer(z["text"], re.sub(r"[、。,.!?！？「」\s]+", "", tk.decode(a, skip_special_tokens=True))), 9 * len(z["text"])); n_ += len(z["text"])
            r.append(round(100 * e_ / max(1, n_), 1))
        return r
    def test(name):
        m.eval(); r = {g: [(z["text"], read(z)) for z in x] for g, x in G.items()}
        say(f"== {name}", {g: f"間違い {100 * sum(min(cer(a, b), 9 * len(a)) for a, b in q) / max(1, sum(len(a) for a, _ in q)):.1f}% / 決まり文句 正解{100 * sum(bool(STOCK.search(a)) for a, _ in q) / max(1, len(q)):.0f}% 読み{100 * sum(bool(STOCK.search(b)) for _, b in q) / max(1, len(q)):.0f}%" for g, q in r.items()}); return r
    again = [f for f in (f"{OUT}/big.pt", os.environ.get("RESUME", ""), *glob.glob(f"{INPUT}/**/big.pt", recursive=True)) if f and os.path.exists(f)]      # 途中で切れたら、一番よかった所から続ける
    if again: m.load_state_dict({a: q.float() for a, q in torch.load(again[0], weights_only=True).items()}); say("前回の続きから")
    def through(b):
        V, M, _ = batch(b, False)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"): m.avhubert(pixel_values=V, padding_mask=M)
    if again: mend(m, through, pack([x for c in tr for x in moving(c)])[:300])
    if os.environ.get("ONLY_TEST"):
        choose_dt(); r = test("直したあと"); m.eval()
        with torch.no_grad():
            for g, q in G.items():
                a = [loss_of([z], False).item() for z in q]; b = []
                for i, z in enumerate(q): v = q[(i + len(q) // 2) % len(q)]["video"]; b.append(loss_of([{**z, "video": torch.cat([v] * math.ceil(len(z["video"]) / len(v)))[:len(z["video"])]}], False).item())
                say(f"{g}: 正しい映像 {sum(a) / len(a):.3f} / すり替え {sum(b) / len(b):.3f} / 正しい方が良かった {100 * sum(x < y for x, y in zip(a, b)) / len(a):.0f}%")
        for g in G:
            for t, o in r[g][:15]: print(f"{g} 正解: {t} | 直したあと: {o}", flush=True)
        torch.save(slim(m.state_dict()), f"{OUT}/big.tmp"); os.replace(f"{OUT}/big.tmp", f"{OUT}/big.pt"); say("全部おわり"); return
    choose_dt(); old = test("前回まで" if again else "学習前"); v0 = losses(); say("損失", v0); q0 = quick(); say("速い読み方での間違い", q0); head = torch.nn.Sequential(torch.nn.LayerNorm(m.avhubert.encoder_embed_dim), torch.nn.Linear(m.avhubert.encoder_embed_dim, len(ABC) + 1)).to(dev)
    ps = [q for n, q in m.named_parameters() if "feature_extractor_audio" not in n]; [q.requires_grad_(False) for n, q in m.named_parameters() if "feature_extractor_audio" in n]
    de = {id(q) for n, q in m.named_parameters() if not n.startswith("avhubert.")}; opt = torch.optim.AdamW([{"params": [q for q in ps if id(q) not in de], "lr": LR}, {"params": [q for q in ps if id(q) in de], "lr": LR * 2}, {"params": list(head.parameters()), "lr": 1e-3}], weight_decay=.01); base = [LR, LR * 2, 1e-3]
    sc = torch.amp.GradScaler("cuda", enabled=DT[0] == torch.float16); nan = 0; t0 = time.time(); it = n = tot = ep = bad = 0; best = (q0[0] + .3 * q0[1], 0) if again else (9e9, None); done = lambda: (time.time() - t0) / 3600 / HOURS; small = 0
    def check():
        nonlocal best, bad
        v = losses(); q = quick(); s = q[0] + .3 * q[1]; good = s < best[0]; bad = 0 if good else bad + 1
        if good:
            best = (s, it); torch.save(slim(m.state_dict()), f"{OUT}/big.tmp"); os.replace(f"{OUT}/big.tmp", f"{OUT}/big.pt")
        say(f"  {ep}周目 {it}回 学習 {tot / max(1, n):.3f} かな {sum(ctc) / max(1, len(ctc)):.2f} 確認 {v} 間違い {q}", "← 最良" if good else "", f"{torch.cuda.max_memory_allocated() / 2**30:.1f}GB" if dev == "cuda" else ""); m.train(); ctc.clear()
    m.train()
    while done() < 1 and bad < STOP:
        ep += 1
        for b in pack([x for x in (tempo(x) for c in even(tr) for x in moving(c)) if 0 < 2 * len(reading(x["text"])) <= len(x["video"])]):
            try:
                l = loss_of(b, True); opt.zero_grad(set_to_none=True)
                if not torch.isfinite(l): nan += 1; assert nan < 50, "損失が壊れた回数が多いので止めます"; continue
                sc.scale(l).backward()
            except torch.cuda.OutOfMemoryError:
                l = None; opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); FRAMES_ = globals()["FRAMES"]; globals()["FRAMES"] = max(200, int(FRAMES_ * .8)); small += 1; say("メモリが足りないので、一度に載せる量を減らします", globals()["FRAMES"]); assert small < 8, "メモリが足りません"; break
            sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(ps, 1.); f = min(1, (it + 1) / 500) * (.5 * (1 + math.cos(math.pi * min(1, done()))) + .02)
            for g, z in zip(opt.param_groups, base): g["lr"] = z * f
            sc.step(opt); sc.update(); it += 1; tot += l.item(); n += 1
            if it in (1, 100): say(f"  {it}回目 {(time.time() - t0) / it:.2f}秒/回 損失 {l.item():.2f}")
            if it % EVERY == 0: check(); tot = n = 0
            if done() >= 1 or bad >= STOP: break
    check(); m.load_state_dict({a: q.float() for a, q in torch.load(f"{OUT}/big.pt" if os.path.exists(f"{OUT}/big.pt") else again[0], weights_only=True).items()}); say("一番よかったのは", best[1], "回目"); new = test("学習後")
    for g in G:
        for (t, o), (_, z) in list(zip(old[g], new[g]))[:15]: print(f"{g} 正解: {t} | 学習前: {o} | 学習後: {z}", flush=True)
    say("全部おわり")

if __name__ == "__main__": main()
