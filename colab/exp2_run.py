"""元モデルが知っている長さ（20文字まで）に切り直すと、会見の動画が学習に効くかを比べる"""
import csv, glob, hashlib, math, os, random, sys, time
import torch, whisper
W = "/tmp/kuchi"; sys.path.insert(0, W); os.environ["MULTIVSR"] = f"{W}/multivsr"
import kuchipaku as k
B = f"{W}/data"; src = k.load_others(f"{B}/collect/clips.csv"); cache = torch.load(f"{B}/cache/clips.pt", weights_only=False)
new = lambda s: not s.startswith("http"); h = lambda t: int(hashlib.md5(t.encode()).hexdigest(), 16)
if not os.path.exists(f"{W}/chars.pt"):                          # 1文字ごとの時刻を出す
    w = whisper.load_model("turbo"); D = {}; t0 = time.time(); bad = 0
    for n, cs in cache["clips"].items():
        if len(cs) != 1 or n[0] not in src or not new(src[n[0]]): continue
        r = w.transcribe(f"{B}/videos/{n[0]}", language="ja", word_timestamps=True, condition_on_previous_text=False, initial_prompt=None)
        ch = []
        for q in (q for s in r["segments"] for q in s["words"]):
            t = k.clean(q["word"]); d = (q["end"] - q["start"]) / max(1, len(t)); ch += [(c, q["start"] + i * d, q["start"] + (i + 1) * d, i == 0) for i, c in enumerate(t)]
        t = "".join(c[0] for c in ch)
        if not t or k.cer(cs[0]["text"], t) > .25 * len(cs[0]["text"]): bad += 1; continue
        D[n[0]] = ch
    torch.save(D, f"{W}/chars.pt"); print(f"時刻 {len(D)}文 / 合わない {bad}文 / {(time.time() - t0) / 60:.1f}分", flush=True); del w; torch.cuda.empty_cache()
D = torch.load(f"{W}/chars.pt", weights_only=False); F = {n[0]: cs[0]["feats"] for n, cs in cache["clips"].items() if len(cs) == 1}
def cut(f, i, j):
    ch = D[f]; a, b = max(0, int(ch[i][1] * 25) - 3), int(math.ceil(ch[j - 1][2] * 25)) + 3
    return {"feats": [x[a:b] for x in F[f]], "text": "".join(c[0] for c in ch[i:j]), "src": src[f]}
def fixed(f):
    out, i, ch = [], 0, D[f]
    while i < len(ch):
        j = min(len(ch), i + 20)
        while j < len(ch) and j > i + 8 and not ch[j][3]: j -= 1      # 単語の途中では切らない
        if j - i >= 4: out.append(cut(f, i, j))
        i = j
    return [c for c in out if len(c["feats"][0]) >= 10]
base = k.load_reader(f"{W}/ckpt/reader.pth")
A = [{**c, "src": src[n[0]]} for n, cs in cache["clips"].items() if n[0] in src and not new(src[n[0]]) for c in cs]
P = [c for f in D for c in fixed(f)]; P = k.matching(base, P, lambda c: True); held = lambda s: h(s) % 6 == 0
V = {"YouTube": [c for c in A if c["src"] in k.HELD], "会見": [c for c in P if held(c["src"])]}
for v in V.values(): v.sort(key=lambda c: h(c["src"] + c["text"]))
V["会見"] = V["会見"][:130]; yt = [c for c in A if c["src"] not in k.HELD]; pr = [c for c in P if not held(c["src"])]; ok = {f for f in D if not held(src[f])}
print("学習 YouTube", len(yt), "会見", len(pr), "| 確認", {a: (len(v), len({c["src"] for c in v})) for a, v in V.items()}, flush=True)
def vl(m):
    m.eval()
    with torch.no_grad(): return [sum(k.loss_of(m, b, False).item() * len(b) for b in k.pack(v, shuffle=False)) / len(v) for v in V.values()]
def cers(m, beam=5): return [100 * sum(k.cer(c["text"], (k.read(m, c["feats"][0], beam=beam, n=1) or [""])[0]) for c in v) / sum(len(c["text"]) for c in v) for v in V.values()]
f3 = lambda x: " / ".join(f"{y:.3f}" if y < 10 else f"{y:.1f}%" for y in x)
print("元モデル 損失", f3(vl(base)), " 誤り", f3(cers(base)), flush=True); S0 = {n: p.detach().cpu().clone() for n, p in base.state_dict().items()}
def moving():                                                     # 毎回ちがう場所から4〜20文字を切り出す
    out = []
    for f in ok:
        ch = D[f]
        for _ in range(max(1, round(len(ch) / 20))):
            L = min(len(ch), random.choice([6, 9, 12, 15, 18, 20, 20, 20])); i = random.randint(0, len(ch) - L); c = cut(f, i, i + L)
            if len(c["feats"][0]) >= 10: out.append(c)
    return out
def go(name, smooth, lr, dec=.4, epochs=10, data=lambda: yt + moving(), stop=3):
    random.seed(0); torch.manual_seed(0); k.SMOOTH = smooth; m = base; m.load_state_dict(S0); t0 = time.time()
    for p in m.parameters(): p.requires_grad_(True)
    for q in (m.tgt_embed, m.generator):
        for p in q.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW([{"params": [p for q in (m.src_embed, m.encoder) for p in q.parameters()], "b": lr}, {"params": list(m.decoder.parameters()), "b": lr * dec}], lr=lr, weight_decay=.01)
    sc = torch.amp.GradScaler("cuda"); ps = [p for g in opt.param_groups for p in g["params"]]; it, steps = 0, epochs * len(k.pack(data(), shuffle=False)); best, keep, bad, line = 9e9, None, 0, []
    for ep in range(epochs):
        m.train()
        for b in k.pack(data()):
            r = min(1, (it + 1) / 60) * (.5 * (1 + math.cos(math.pi * min(1, it / steps))) + .02); it += 1
            for g in opt.param_groups: g["lr"] = g["b"] * r
            opt.zero_grad(set_to_none=True); sc.scale(k.loss_of(m, b, True)).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(ps, 1.0); sc.step(opt); sc.update()
        v = vl(m); line.append(f3(v)); s = sum(v)
        if s < best: best, keep, bad = s, {n: p.detach().cpu().clone() for n, p in m.state_dict().items()}, 0
        else: bad += 1
        if bad >= stop: break
    m.load_state_dict(keep); c = cers(m); print(f"[{name}] 損失 {' → '.join(line)} | 誤り {f3(c)} | {(time.time() - t0) / 60:.1f}分", flush=True); return keep
go("切り直し・平滑化なし", 0, 5e-5)
go("切り直し・平滑化0.1", .1, 5e-5)
go("切り直し・平滑化なし・ゆっくり", 0, 1.5e-5)
go("切り直し・平滑化なし・速く", 0, 1.2e-4)
go("YouTubeだけ・平滑化なし", 0, 5e-5, data=lambda: yt)
print("実験おわり", flush=True)
