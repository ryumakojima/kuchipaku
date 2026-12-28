import copy, hashlib, math, random, sys, time
import torch
W = "/tmp/kuchi"; sys.path.insert(0, W)
import kuchipaku as k
B = f"{W}/data"; src = k.load_others(f"{B}/collect/clips.csv"); cache = torch.load(f"{B}/cache/clips.pt", weights_only=False)
C = [{**c, "src": src[n[0]]} for n, cs in cache["clips"].items() if n[0] in src for c in cs]
base = k.load_reader(f"{W}/ckpt/reader.pth"); C = k.matching(base, C, lambda c: not c["src"].startswith("http"))
h = lambda t: int(hashlib.md5(t.encode()).hexdigest(), 16)
new = lambda c: not c["src"].startswith("http")
V = {"YouTube": [c for c in C if c["src"] in k.HELD], "会見": [c for c in C if new(c) and h(c["src"]) % 6 == 0]}      # 学習に使わない人
for v in V.values(): v.sort(key=lambda c: h(c["src"] + c["text"]))
V["会見"] = V["会見"][:110]; tr = [c for c in C if c["src"] not in k.HELD and not (new(c) and h(c["src"]) % 6 == 0)]
print("学習", len(tr), {a: (len(v), len({c["src"] for c in v})) for a, v in V.items()}, flush=True)
def vl(m):
    m.eval()
    with torch.no_grad(): return [sum(k.loss_of(m, b, False).item() * len(b) for b in k.pack(v, shuffle=False)) / len(v) for v in V.values()]
def cers(m):
    out = []
    for v in V.values(): out.append(100 * sum(k.cer(c["text"], (k.read(m, c["feats"][0], beam=5, n=1) or [""])[0]) for c in v) / sum(len(c["text"]) for c in v))
    return out
f = lambda x: " / ".join(f"{y:.3f}" if y < 10 else f"{y:.1f}%" for y in x)
print("元モデル 損失", f(vl(base)), " 誤り", f(cers(base)), flush=True); S0 = {n: p.detach().cpu().clone() for n, p in base.state_dict().items()}
def go(name, smooth, lr, dec=.4, epochs=8, wd=.01, warm=60):
    random.seed(0); torch.manual_seed(0); k.SMOOTH = smooth; m = base; m.load_state_dict(S0); t0 = time.time()
    for p in m.parameters(): p.requires_grad_(True)
    for q in (m.tgt_embed, m.generator):
        for p in q.parameters(): p.requires_grad_(False)
    if not dec:
        for p in m.decoder.parameters(): p.requires_grad_(False)
    G = [{"params": [p for q in (m.src_embed, m.encoder) for p in q.parameters()], "b": lr}] + ([{"params": list(m.decoder.parameters()), "b": lr * dec}] if dec else [])
    opt = torch.optim.AdamW(G, lr=lr, weight_decay=wd); sc = torch.amp.GradScaler("cuda"); ps = [p for g in opt.param_groups for p in g["params"]]
    it, steps = 0, epochs * len(k.pack(tr, shuffle=False)); best, keep, bad, line = 9e9, None, 0, []
    for ep in range(epochs):
        m.train()
        for b in k.pack(tr):
            r = min(1, (it + 1) / warm) * (.5 * (1 + math.cos(math.pi * min(1, it / steps))) + .02); it += 1
            for g in opt.param_groups: g["lr"] = g["b"] * r
            opt.zero_grad(set_to_none=True); sc.scale(k.loss_of(m, b, True)).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(ps, 1.0); sc.step(opt); sc.update()
        v = vl(m); line.append(f(v)); s = sum(v)
        if s < best: best, keep, bad = s, {n: p.detach().cpu().clone() for n, p in m.state_dict().items()}, 0
        else: bad += 1
        if bad >= 3: break
    m.load_state_dict(keep); c = cers(m)
    mid = {n: (S0[n] + keep[n]) / 2 if keep[n].is_floating_point() else keep[n] for n in keep}; m.load_state_dict(mid)
    print(f"[{name}] 損失 {' → '.join(line)} | 誤り {f(c)} | 元と半々 {f(vl(m))} {f(cers(m))} | {(time.time() - t0) / 60:.1f}分", flush=True)
go("今まで", .1, 5e-5)
go("平滑化なし", 0, 5e-5)
go("平滑化なし・ゆっくり", 0, 1.5e-5)
go("平滑化なし・速く", 0, 1.5e-4)
go("平滑化なし・口側だけ", 0, 5e-5, dec=0)
go("平滑化なし・文側も同じ", 0, 3e-5, dec=1)
print("実験おわり", flush=True)
