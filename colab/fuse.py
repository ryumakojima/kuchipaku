"""文脈の使い方を変えて試す（CPUだけ）。読み終わってから選び直すのではなく、1文字読むごとに
  口の動きの点 − いまのAIが口を見ずに書きがちな文の点 × a ＋ 前の文を見た言葉のAI（文字単位、90M）の点 × b
で候補を伸ばす"""
import glob, json, math, os, random, subprocess, sys, tarfile, time
FILES = __FILES__
W = os.environ.setdefault("KUCHI", "/tmp/kuchi"); INPUT = os.environ.get("INPUT", "/kaggle/input"); OUT = os.environ.get("OUT", "/kaggle/working"); os.environ.setdefault("MULTIVSR", f"{W}/multivsr"); T0 = time.time()
os.makedirs(W, exist_ok=True); sh = lambda c: subprocess.run(c, shell=True, check=True); say = lambda *a: print(f"[{(time.time() - T0) / 60:.0f}分]", *a, flush=True)
for n, c in FILES.items(): open(f"{W}/{n}", "w", encoding="utf-8").write(c)

def main():
    sh(f"{sys.executable} -m pip install -q openai-whisper einops linear-attention-transformer==0.19.1 sentencepiece"); sh(f"[ -d {W}/multivsr ] || git clone -q --depth 1 https://github.com/Sindhu-Hegde/multivsr {W}/multivsr")
    with tarfile.open(max([f for f in glob.glob(f"{INPUT}/**/kuchipaku_state.bin", recursive=True) if "kuchipaku-n" not in f], key=os.path.getmtime)) as t: t.extractall(W, filter="data")
    sys.path.insert(0, W); import torch, kuchipaku as k
    B = f"{W}/data"; who = k.load_others(f"{B}/collect/clips.csv"); cache = torch.load(f"{B}/cache/clips.pt", weights_only=False); yt = [{**c, "src": who[a[0]]} for a, cs in cache["clips"].items() if who.get(a[0], "").startswith("http") for c in cs]
    press = torch.load(glob.glob(f"{INPUT}/**/long.pt", recursive=True)[0], weights_only=False); far = lambda s: int(__import__("hashlib").md5(s.encode()).hexdigest(), 16) % 8 == 0
    tr, va = k.split(yt); cutup = lambda cs: [p for c in cs for p in k.pieces(c)]; rnd = random.Random(0)
    val = {"YouTubeの人": cutup(va), "会見の人": rnd.sample(P := cutup([c for c in press if far(c["src"])]), min(120, len(P)))}; pool = [p["text"] for p in cutup(tr + [c for c in press if not far(c["src"])]) if len(p["text"]) >= 4]
    m = k.load_reader(f"{B}/model.pt").eval(); Q = Quick(k, m, [c["text"] for c in yt + press] + [x for c in {c for q in yt + press for c in q["text"]} | {"あ"} for x in (c, "あ" + c)]); at = {int(t): i for i, t in enumerate(Q.ids)}; say({g: len(x) for g, x in val.items()}, "文字の種類", len(Q.ids)); D = {}
    @torch.no_grad()
    def lips(feats, texts):                                 # この口の動きで、それぞれの文が書かれる確からしさ（対数）
        f = feats.float()[None]; e, M = m.encode(f, torch.ones(1, 1, f.shape[1], dtype=torch.long)); out = [0.] * len(texts); I = [k.tok.encode(k.spell(t)) + [k.EOT] for t in texts]; order = sorted(range(len(I)), key=lambda i: len(I[i])); n0 = len(k.PROMPT)
        for a in range(0, len(order), 32):
            b = order[a:a + 32]; L = max(len(I[i]) for i in b); X = torch.tensor([k.PROMPT + I[i][:-1] + [k.EOT] * (L - len(I[i])) for i in b]); T = X.shape[1]; tm = torch.tril(torch.ones(1, T, T, dtype=torch.long)).expand(len(b), -1, -1)
            h = m.decoder(m.tgt_embed(X), e.expand(len(b), -1, -1), M.expand(len(b), -1, -1), tm)[:, n0 - 1:]; p = (h @ Q.W.T + Q.b).log_softmax(-1)
            for j, i in enumerate(b): out[i] = sum(float(p[j, q, at[t]]) for q, t in enumerate(I[i]))
        return out
    # ---- 前の文（文脈）。YouTubeは同じ動画のすぐ前の字幕、会見は同じ場面のすぐ前
    import re, collections
    name = lambda a: re.match(r"(.+)_(\d+)\.", a[0]); line = {}
    for a, cs in cache["clips"].items():
        if name(a): line[name(a)[1], int(name(a)[2])] = "".join(c["text"] for c in cs)
    def yt_past(c):
        a = next((a for a, cs in cache["clips"].items() if any(x["text"] == c["text"] for x in cs) and who.get(a[0]) == c["src"]), None); g = a and name(a)
        return "。".join(line[g[1], n] for n in range(int(g[2]) - 3, int(g[2])) if (g[1], n) in line) if g else ""
    val["YouTubeの人"] = [{**c, "past": yt_past(c)} for c in cutup(va)]; pr = []
    for c in [c for c in press if far(c["src"])]:
        past = ""
        for p in k.pieces(c): pr.append({**p, "past": past}); past += p["text"]
    val["会見の人"] = random.Random(0).sample([p for p in pr if p["past"]], min(60, sum(bool(p["past"]) for p in pr))); say({g: (len(x), "前の文あり", sum(bool(c["past"]) for c in x)) for g, x in val.items()}, [(c["past"][-25:], c["text"]) for c in val["YouTubeの人"][3:6]])
    B = Quick(k, m, []); B.ids, B.W, B.b, B.eot = Q.ids, Q.W, Q.b, Q.eot; mid = torch.cat([c["feats"][0].float() for c in rnd.sample(tr, min(40, len(tr)))]).mean(0); lm, tk = load_lm()
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]; back = {chr(b): b for b in keep}; back.update({chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in keep)})
    raw = [b"" if int(t) == k.EOT else bytes(back[c] for c in k.tok.tokenizer.convert_ids_to_tokens(int(t))) for t in Q.ids]; chars = sorted({c for x in yt + press for c in x["text"]}); one = {c: tk(c, add_special_tokens=False).input_ids for c in chars}; one = {c: v[-1] for c, v in one.items() if v}; pre = collections.defaultdict(list)
    for c, i in one.items():
        b = c.encode()
        for n in range(1, len(b)): pre[b[:n]].append(i)
    pre = {b: torch.tensor(v) for b, v in pre.items()}; memo = {}
    @torch.no_grad()
    def nexts(past, ts):                                    # それぞれの書きかけの、次の文字の確率
        want = [t for t in dict.fromkeys(ts) if t not in memo]
        if want:
            I = [[tk.bos_token_id] + tk(past[-50:] + ("。" if past else "") + t, add_special_tokens=False).input_ids for t in want]; T = max(map(len, I)); X = torch.tensor([i + [0] * (T - len(i)) for i in I]); A = torch.tensor([[1] * len(i) + [0] * (T - len(i)) for i in I]); o = lm(input_ids=X, attention_mask=A).logits
            for j, t in enumerate(want): memo[t] = o[j, len(I[j]) - 1].float().log_softmax(-1)
        return [memo[t] for t in ts]
    @torch.no_grad()
    def lps(past, ts):                                      # 文ぜんぶの確率
        p = [tk.bos_token_id] + (tk(past[-50:] + "。", add_special_tokens=False).input_ids if past else []); I = [p + tk(t, add_special_tokens=False).input_ids for t in ts]; T = max(map(len, I)); X = torch.tensor([i + [0] * (T - len(i)) for i in I]); A = torch.tensor([[1] * len(i) + [0] * (T - len(i)) for i in I]); z = lm(input_ids=X, attention_mask=A).logits[:, :-1].float().log_softmax(-1).gather(2, X[:, 1:, None])[..., 0] * A[:, 1:]; return z[:, len(p) - 1:].sum(1).tolist()
    @torch.no_grad()
    def fuse(feats, past, a, b, bonus, N=16, K=48):
        memo.clear(); h, g = Q.begin(feats), B.begin(mid.expand(len(feats), -1)); H = [([], "", b"", 0., 0.)]; V, I = torch.zeros(1), torch.zeros(1); F = {}; top = 20 + 20 * len(feats) // 25      # H = (文字番号, できた文, 書きかけの1文字, 言葉の点, 途中の点)
        for i in range(top):
            lv, li = (h @ Q.W.T + Q.b).log_softmax(-1) + V[:, None], (g @ Q.W.T + Q.b).log_softmax(-1) + I[:, None]; nx = nexts(past, [x[1] for x in H]) if b else [None] * len(H); S = lv - a * li + torch.tensor([b * x[3] + bonus * len(x[1]) for x in H])[:, None]; C = []
            for v, j in zip(*S.flatten().topk(min(K * 2, S.numel()))):
                q, w = divmod(int(j), S.shape[1]); ids, t, part, ls, _ = H[q]; x, y = float(lv[q, w]), float(li[q, w])
                if w == Q.eot:
                    if not part and t: s = x - a * y + b * ls + bonus * len(t); F[t] = max(F.get(t, -1e9), s)
                    continue
                r = part + (raw[w].lstrip(b" ") if not part else raw[w]); mine = 0.
                try: c = r.decode(); ok = True
                except UnicodeDecodeError: ok = False
                if ok and r:
                    if len(c) != 1 or c not in one: continue
                    t, r, ls = t + c, b"", ls + (float(nx[q][one[c]]) if b else 0)
                elif r:
                    if r not in pre: continue
                    mine = float(nx[q][pre[r]].logsumexp(0)) if b else 0
                C.append((x - a * y + b * (ls + mine) + bonus * len(t), q, w, x, y, (ids + [w], t, r, ls, mine)))
            C.sort(key=lambda z: -z[0]); seen = set(); L = []
            for z in C:
                key = (z[5][1], z[5][2], raw[z[2]] == b" ")
                if key not in seen: seen.add(key); L.append(z)
                if len(L) == N: break
            if not L or (F and L[0][0] < max(F.values()) - 4): break
            o = torch.tensor([z[1] for z in L]); 
            for Z in (Q, B): Z.C = [(x[o], y[o]) for x, y in Z.C]
            nt = Q.ids[[z[2] for z in L]]; V, I = torch.tensor([z[3] for z in L]), torch.tensor([z[4] for z in L]); H = [z[5] for z in L]; h, g = Q.step(nt, len(k.PROMPT) + i), B.step(nt, len(k.PROMPT) + i)
        return sorted(F, key=lambda t: -F[t])[:12] or [""]
    SET = {"口だけ＋引く": (.4, 0, 0), "弱く": (.3, .3, .5), "中くらい": (.5, .5, .5), "強く": (.7, .7, .5)}; R = {}
    def show(g, rs):
        n = sum(len(r["ref"]) for r in rs); line = {"そのまま": [r["plain"] for r in rs], **{s: [r["top"][s] for r in rs] for s in SET}}; say(g, len(rs), "文", " / ".join(f"{s} {100 * sum(k.cer(r['ref'], h) for r, h in zip(rs, hs)) / n:.1f}%" for s, hs in line.items()), f"/ 候補の中の最良 {100 * sum(min(k.cer(r['ref'], h) for h in r['c']) for r in rs) / n:.1f}%")
        grid = [(a, b, l) for a in (0, .2, .4, .6, .8) for b in (0, .15, .3, .5, .7, 1) for l in (-1, -.5, 0, .5, 1, 2, 3)]
        def err(r, w, key): s = [v - w[0] * i + w[1] * l + w[2] * len(h) for v, i, l, h in zip(r["v"], r["i"], r[key], r["c"])]; return k.cer(r["ref"], r["c"][s.index(max(s))])
        for title, key, use in (("口だけ", "n", lambda w: w[0] == 0 and w[1] == 0), ("口−くせ", "n", lambda w: w[1] == 0), ("口＋言葉", "n", lambda w: w[0] == 0), ("口＋言葉（前の文あり）", "y", lambda w: w[0] == 0), ("口−くせ＋言葉", "n", lambda w: True), ("口−くせ＋言葉（前の文あり）", "y", lambda w: True)):
            E = {w: [err(r, w, key) for r in rs] for w in grid if use(w)}; w = [min(E, key=lambda w: sum(E[w][h::2])) for h in (0, 1)]; say(f"   {title}: {100 * (sum(E[w[0]][1::2]) + sum(E[w[1]][0::2])) / n:.1f}%  強さ {w}")
    for g, x in val.items():
        R[g] = []
        for i, c in enumerate(x):
            f = c["feats"][0]; p = list(Q.read(f, 12)); r = {"ref": c["text"], "past": c["past"], "plain": p[0], "top": {}}; pool = dict.fromkeys(p)
            for s, w in SET.items(): z = fuse(f, c["past"], *w); r["top"][s] = z[0]; pool.update(dict.fromkeys(z))
            r["c"] = [t for t in pool if t and all(i in at for i in k.tok.encode(k.spell(t)))] or ["あ"]; r["v"], r["i"] = lips(f, r["c"]), lips(mid.expand(len(f), -1), r["c"]); r["n"] = lps("", r["c"]); r["y"] = lps(c["past"], r["c"]) if c["past"] else r["n"]; R[g].append(r)
            if i in (1, 5): say(g, i, c["past"][-20:], "| 正解", c["text"], "| そのまま", p[0], "|", r["top"])
            if i % 25 == 24: show(g, R[g])
        show(g, R[g]); json.dump(R, open(f"{OUT}/fuse.json", "w"), ensure_ascii=False)
    say("全部おわり")

def load_lm():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    n = "ku-nlp/gpt2-small-japanese-char"; tk = AutoTokenizer.from_pretrained(n); import torch; return AutoModelForCausalLM.from_pretrained(n, torch_dtype=torch.float32).eval(), tk

class Quick:
    """途中の計算を使い回す、速い読み取り。候補と、その確からしさ（対数）を返す"""
    def __init__(s, k, m, texts):
        import torch
        s.k, s.m = k, m.eval(); s.ids = torch.tensor(sorted({t for x in texts for t in k.tok.encode(k.spell(x))} | {k.EOT})); g = m.generator.proj; s.W, s.b = g.weight[s.ids].detach(), g.bias[s.ids].detach(); s.eot = s.ids.tolist().index(k.EOT)
    def att(s, a, q, K, V):
        import torch
        B = q.shape[0]; z = torch.nn.functional.scaled_dot_product_attention(a.linears[0](q).view(B, 1, a.h, a.d_k).transpose(1, 2), K, V); return a.linears[3](z.transpose(1, 2).reshape(B, 1, -1))
    def step(s, t, i):
        """最後の1文字 t (B,) を足したときの、次の文字の確率"""
        x = s.m.tgt_embed[0](t[:, None]) + s.m.tgt_embed[1].pe[:, i:i + 1]; B = len(t)
        for n, l in enumerate(s.m.decoder.layers):
            import torch
            q = l.sublayer[0].norm(x); a = l.self_attn; K, V = (a.linears[j](q).view(B, 1, a.h, a.d_k).transpose(1, 2) for j in (1, 2)); s.C[n] = (K, V) if s.C[n] is None else (torch.cat([s.C[n][0], K], 2), torch.cat([s.C[n][1], V], 2)); x = x + s.att(a, q, *s.C[n])
            x = x + s.att(l.src_attn, l.sublayer[1].norm(x), *(y.expand(B, -1, -1, -1) for y in s.X[n])); x = l.sublayer[2](x, l.feed_forward)
        return s.m.decoder.norm(x)[:, 0]
    def begin(s, feats):
        import torch
        f = feats.float()[None]; e, _ = s.m.encode(f, torch.ones(1, 1, f.shape[1], dtype=torch.long)); s.X = []; s.C = [None] * len(s.m.decoder.layers)
        for l in s.m.decoder.layers: a = l.src_attn; s.X.append(tuple(a.linears[j](e).view(1, -1, a.h, a.d_k).transpose(1, 2) for j in (1, 2)))
        for i, t in enumerate(s.k.PROMPT): h = s.step(torch.tensor([t]), i)
        return h
    def read(s, feats, N):
        import re, torch
        with torch.no_grad():
            h = s.begin(feats); S, P, F = [[]], torch.zeros(1), []; top = 20 + 20 * len(feats) // 25
            for i in range(top):
                L = P[:, None] + (h @ s.W.T + s.b).log_softmax(-1); lp = (6 + i) / 6; v, j = L.flatten().topk(min(2 * N, L.numel())); keep = []
                for a, b in zip(v.tolist(), j.tolist()):
                    q, w = divmod(b, L.shape[1])
                    if w == s.eot: F.append((a / lp, a, S[q]))
                    elif len(keep) < N: keep.append((q, w, a))
                F = sorted(F, key=lambda x: -x[0])[:N]
                if len(F) >= N and keep[0][2] / lp < F[-1][0]: break
                o = torch.tensor([q for q, _, _ in keep]); s.C = [(K[o], V[o]) for K, V in s.C]; S = [S[q] + [int(s.ids[w])] for q, w, _ in keep]; P = torch.tensor([a for _, _, a in keep]); h = s.step(s.ids[[w for _, w, _ in keep]], len(s.k.PROMPT) + i)
        out = {}
        for _, a, x in F or [(0, float(P[0]), S[0])]:
            t = re.sub(r"[\s\ufffd]+", "", s.k.tok.decode(x, skip_special_tokens=True))
            if t and t not in out: out[t] = a
        return out or {"": -99.}


if __name__ == "__main__": main()
