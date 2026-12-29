"""4000文の一覧から選ぶとき、話した長さと、前の文（文脈）を使うと、どれだけ良くなるかを測る（CPUだけ）"""
import glob, json, math, os, random, subprocess, sys, tarfile, time
FILES = __FILES__
W = os.environ.setdefault("KUCHI", "/tmp/kuchi"); INPUT = os.environ.get("INPUT", "/kaggle/input"); OUT = os.environ.get("OUT", "/kaggle/working"); os.environ.setdefault("MULTIVSR", f"{W}/multivsr"); T0 = time.time()
os.makedirs(W, exist_ok=True); sh = lambda c: subprocess.run(c, shell=True, check=True); say = lambda *a: print(f"[{(time.time() - T0) / 60:.0f}分]", *a, flush=True)
for n, c in FILES.items(): open(f"{W}/{n}", "w", encoding="utf-8").write(c)
MORE = int(os.environ.get("MORE", 115))
USUAL = "了解です 了解 ありがとう ありがとうございます おつかれさま お疲れさまです おはよう おはようございます おやすみ こんにちは ごめん すみません 今から帰る 今から行く もうすぐ着く 今着いた 今向かってる ちょっと待って ちょっと遅れる 今どこにいる 何してるの 何時に集まる あとで連絡する あとで電話する 今電車の中 今話せない 今授業中 大丈夫です 大丈夫だよ いいよ いいね わかった わからない もう一回言って お願いします よろしくお願いします お腹すいた ご飯食べた 明日空いてる また明日 楽しみにしてる 助けてください トイレはどこですか 水をください"

def main():
    sh(f"{sys.executable} -m pip install -q openai-whisper einops linear-attention-transformer==0.19.1 sentencepiece"); sh(f"[ -d {W}/multivsr ] || git clone -q --depth 1 https://github.com/Sindhu-Hegde/multivsr {W}/multivsr")
    with tarfile.open(max([f for f in glob.glob(f"{INPUT}/**/kuchipaku_state.bin", recursive=True) if "kuchipaku-n" not in f], key=os.path.getmtime)) as t: t.extractall(W, filter="data")
    sys.path.insert(0, W); import torch, kuchipaku as k
    B = f"{W}/data"; who = k.load_others(f"{B}/collect/clips.csv"); cache = torch.load(f"{B}/cache/clips.pt", weights_only=False); yt = [{**c, "src": who[a[0]]} for a, cs in cache["clips"].items() if who.get(a[0], "").startswith("http") for c in cs]
    press = torch.load(glob.glob(f"{INPUT}/**/long.pt", recursive=True)[0], weights_only=False); far = lambda s: int(__import__("hashlib").md5(s.encode()).hexdigest(), 16) % 8 == 0
    tr, va = k.split(yt); cutup = lambda cs: [p for c in cs for p in k.pieces(c)]; rnd = random.Random(0)
    val = {"YouTubeの人": cutup(va), "会見の人": rnd.sample(P := cutup([c for c in press if far(c["src"])]), min(120, len(P)))}; pool = [p["text"] for p in cutup(tr + [c for c in press if not far(c["src"])]) if len(p["text"]) >= 4]
    m = k.load_reader(f"{B}/model.pt").eval(); Q = Quick(k, m, [c["text"] for c in yt + press + cutup(yt + press)] + [k.clean(t) for t in USUAL.split()]); at = {int(t): i for i, t in enumerate(Q.ids)}; say({g: len(x) for g, x in val.items()}, "文字の種類", len(Q.ids)); D = {}
    @torch.no_grad()
    def lips(feats, texts):                                 # この口の動きで、それぞれの文が書かれる確からしさ（対数）
        f = feats.float()[None]; e, M = m.encode(f, torch.ones(1, 1, f.shape[1], dtype=torch.long)); out = [0.] * len(texts); I = [k.tok.encode(k.spell(t)) + [k.EOT] for t in texts]; order = sorted(range(len(I)), key=lambda i: len(I[i])); n0 = len(k.PROMPT)
        for a in range(0, len(order), 32):
            b = order[a:a + 32]; L = max(len(I[i]) for i in b); X = torch.tensor([k.PROMPT + I[i][:-1] + [k.EOT] * (L - len(I[i])) for i in b]); T = X.shape[1]; tm = torch.tril(torch.ones(1, T, T, dtype=torch.long)).expand(len(b), -1, -1)
            h = m.decoder(m.tgt_embed(X), e.expand(len(b), -1, -1), M.expand(len(b), -1, -1), tm)[:, n0 - 1:]; p = (h @ Q.W.T + Q.b).log_softmax(-1)
            for j, i in enumerate(b): out[i] = sum(float(p[j, q, at[t]]) for q, t in enumerate(I[i]))
        return out
    B2 = Quick(k, m, []); B2.ids, B2.W, B2.b, B2.eot = Q.ids, Q.W, Q.b, Q.eot; z = cutup(tr); mid = torch.cat([c["feats"][0].float() for c in rnd.sample(z, min(40, len(z)))]).mean(0); rnd = random.Random(0)
    def plant(texts):
        root = {}
        for t in texts:
            n = root
            for i in k.tok.encode(k.spell(t)): n = n.setdefault(at[i] if i in at else -1, {})
            n["end"] = t
        root.pop(-1, None); return root
    import re, collections
    name = lambda a: re.match(r"(.+)_(\d+)\.", a[0]); line = {}
    for a, cs in cache["clips"].items():
        if name(a): line[name(a)[1], int(name(a)[2])] = "".join(c["text"] for c in cs)
    def yt_past(c):
        a = next((a for a, cs in cache["clips"].items() if any(x["text"] == c["text"] for x in cs) and who.get(a[0]) == c["src"]), None); g = a and name(a)
        return "。".join(line[g[1], n] for n in range(int(g[2]) - 3, int(g[2])) if (g[1], n) in line) if g else ""
    lm, tk = load_lm()
    @torch.no_grad()
    def lps(past, ts):                                      # 文ぜんぶの確率
        p = [tk.bos_token_id] + (tk(past[-50:] + "。", add_special_tokens=False).input_ids if past else []); I = [p + tk(t, add_special_tokens=False).input_ids for t in ts]; T = max(map(len, I)); X = torch.tensor([i + [0] * (T - len(i)) for i in I]); A = torch.tensor([[1] * len(i) + [0] * (T - len(i)) for i in I]); z = lm(input_ids=X, attention_mask=A).logits[:, :-1].float().log_softmax(-1).gather(2, X[:, 1:, None])[..., 0] * A[:, 1:]; return z[:, len(p) - 1:].sum(1).tolist()
    @torch.no_grad()
    def choose(feats, root, wide=(24,), gap=14., a=.85):
        """wide = 1歩ごとに残す数（最後の数をくり返す）"""
        h, g = Q.begin(feats), B2.begin(mid.expand(len(feats), -1)); live = [root]; V, I = torch.zeros(1), torch.zeros(1); out = {}; i = 0
        while live:
            lv, li = (h @ Q.W.T + Q.b).log_softmax(-1) + V[:, None], (g @ Q.W.T + Q.b).log_softmax(-1) + I[:, None]; q, w, nd = [], [], []
            for j, n in enumerate(live):
                for y, c in n.items():
                    if y == "end": out[c] = (float(lv[j, Q.eot]), float(li[j, Q.eot]))
                    elif y != -1: q.append(j); w.append(y); nd.append(c)
            if not q: break
            q, w = torch.tensor(q), torch.tensor(w); x, y = lv[q, w], li[q, w]; s = x - a * y; o = s.argsort(descending=True)[:wide[min(i, len(wide) - 1)]]; o = o[s[o] > s[o[0]] - gap]; live = [nd[t] for t in o.tolist()]; V, I, p, nt = x[o], y[o], q[o], Q.ids[w[o]]
            for Z in (Q, B2): Z.C = [(K[p], U[p]) for K, U in Z.C]
            h, g = Q.step(nt, len(k.PROMPT) + i), B2.step(nt, len(k.PROMPT) + i); i += 1
        return out
    def head(c): n = rnd.randint(5, 8); f = c["feats"][0]; return c if len(c["text"]) <= 9 else {**c, "text": c["text"][:n], "feats": [f[:round(len(f) * n / len(c["text"])) + 3]]}
    X = [{**c, "past": yt_past(c)} for c in cutup(va)]; allp = list(dict.fromkeys(t for t in pool if len(t) >= 5)); G = {"短い文": ([head(c) for c in X], list(dict.fromkeys(t[:rnd.randint(5, 8)] for t in allp))), "ふつうの文": (X, allp)}
    P = [(len(c["feats"][0]) / 25, len(c["text"])) for c in z if len(c["text"]) >= 5]; r = sum(n for _, n in P) / sum(t for t, _ in P); sd = (sum((n / t - r) ** 2 for t, n in P) / len(P)) ** .5; say(f"1秒 {r:.1f}文字 ± {sd:.1f}"); D = {}
    SCH = {"24ずつ": ((24,), 14.), "はじめ広く": ((96, 96, 64, 64, 48, 48, 32, 32, 24), 18.), "ずっと広く": ((96,), 22.)}
    for g, (x, other) in G.items():
        rnd.shuffle(other); own = list(dict.fromkeys(c["text"] for c in x)); L = own + [t for t in other if t not in own][:4000 - len(own)]; root = plant(L); D[g] = []; hits = {s: [0, 0, 0., 0] for s in SCH}
        for i, c in enumerate(x):
            f, T = c["feats"][0], len(c["feats"][0]) / 25; row = {"ref": c["text"], "past": c["past"], "T": T}
            for s, (wide, gap) in SCH.items():
                if s == "ずっと広く" and i % 3: continue
                t0 = time.time(); o = choose(f, root, wide, gap); fit = sorted(o, key=lambda t: -(o[t][0] - .85 * o[t][1])); H = hits[s]; H[0] += fit[:1] == [c["text"]]; H[1] += c["text"] in o; H[2] += time.time() - t0; H[3] += 1
                if s == "はじめ広く": row["c"] = fit[:24]; row["fit"] = [o[t][0] - .85 * o[t][1] for t in row["c"]]
            row["n"] = lps("", row["c"]); row["y"] = lps(c["past"], row["c"]) if c["past"] else row["n"]; D[g].append(row)
            if i % 30 == 29 or i == len(x) - 1:
                say(g, i + 1, "文 / 一覧", len(L), " / ".join(f"{s}: 1番目 {100 * a / n:.0f}% 残っていた {100 * b / n:.0f}% 1文{t / n:.1f}秒" for s, (a, b, t, n) in hits.items() if n)); rs = D[g]; json.dump(D, open(f"{OUT}/phrase5.json", "w"), ensure_ascii=False)
                def rank(r, w, key): return sorted(range(len(r["c"])), key=lambda j: -(r["fit"][j] - w[0] * .5 * ((len(r["c"][j]) / max(.2, r["T"]) - r_) / sd) ** 2 + w[1] * r[key][j] + w[2] * len(r["c"][j])))
                r_ = sum(n for _, n in P) / sum(t for t, _ in P); grid = [(a, b, l) for a in (0, .5, 1, 2, 4) for b in (0, .1, .2, .35, .5, .7) for l in (0, .5, 1, 2)]
                for title, key, use in (("口だけ", "n", lambda w: w == (0, 0, 0)), ("＋長さ", "n", lambda w: w[1] == 0), ("＋言葉", "n", lambda w: w[0] == 0), ("＋文脈", "y", lambda w: w[0] == 0), ("＋長さ＋言葉", "n", lambda w: True), ("＋長さ＋文脈", "y", lambda w: True)):
                    E = {w: [[r["c"][j] for j in rank(r, w, key)[:3]] for r in rs] for w in grid if use(w)}; ok = {w: [e[:1] == [r["ref"]] for e, r in zip(v, rs)] for w, v in E.items()}; best = [max(E, key=lambda w: sum(ok[w][h::2])) for h in (0, 1)]; pick = [E[best[1 - q % 2]][q] for q in range(len(rs))]
                    say(f"   {title}: 1番目 {100 * sum(e[:1] == [r['ref']] for e, r in zip(pick, rs)) / len(rs):.0f}% 3番目まで {100 * sum(r['ref'] in e for e, r in zip(pick, rs)) / len(rs):.0f}% 文字の誤り {100 * sum(k.cer(r['ref'], (e or [''])[0]) for e, r in zip(pick, rs)) / sum(len(r['ref']) for r in rs):.1f}%  強さ {best}")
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
