"""よく使う文の一覧から選ぶやり方を、短い文でも測る。ふだんの出やすさをどう引くか、一覧にない文をどう見分けるかも比べる（CPUだけ）"""
import glob, json, math, os, random, subprocess, sys, tarfile, time
FILES = __FILES__
W = os.environ.setdefault("KUCHI", "/tmp/kuchi"); INPUT = os.environ.get("INPUT", "/kaggle/input"); OUT = os.environ.get("OUT", "/kaggle/working"); os.environ.setdefault("MULTIVSR", f"{W}/multivsr"); T0 = time.time()
os.makedirs(W, exist_ok=True); sh = lambda c: subprocess.run(c, shell=True, check=True); say = lambda *a: print(f"[{(time.time() - T0) / 60:.0f}分]", *a, flush=True)
for n, c in FILES.items(): open(f"{W}/{n}", "w", encoding="utf-8").write(c)
MORE = int(os.environ.get("MORE", 115))
USUAL = "了解です 了解 ありがとう ありがとうございます おつかれさま お疲れさまです おはよう おはようございます おやすみ こんにちは ごめん すみません 今から帰る 今から行く もうすぐ着く 今着いた 今向かってる ちょっと待って ちょっと遅れる 今どこにいる 何してるの 何時に集まる あとで連絡する あとで電話する 今電車の中 今話せない 今授業中 大丈夫です 大丈夫だよ いいよ いいね わかった わからない もう一回言って お願いします よろしくお願いします お腹すいた ご飯食べた 明日空いてる また明日 楽しみにしてる 助けてください トイレはどこですか 水をください"

def main():
    sh(f"{sys.executable} -m pip install -q openai-whisper einops linear-attention-transformer==0.19.1"); sh(f"[ -d {W}/multivsr ] || git clone -q --depth 1 https://github.com/Sindhu-Hegde/multivsr {W}/multivsr")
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
    import re; sys.path.insert(0, W); z = cutup(tr); usual = [k.clean(t) for t in USUAL.split()]
    # ---- 1. ページと同じ選び方（強さは固定）で、当てる割合とまちがって選ぶ割合
    D = {}
    for f in sorted(glob.glob(f"{INPUT}/**/phrase_*.json", recursive=True)): D[f] = json.load(open(f, encoding="utf-8")); say(os.path.basename(f), len(D[f]["refs"]), D[f]["refs"][:3])
    def stats(d, a, b, who, K, seed=0):
        """一覧 = はじめからの文 + 自分で足した文K個。言った文が一覧にあるとき（hit）と、ないとき（no）の、1番の合い具合・2番との差・当たりか・3番目までか"""
        T, S = d["texts"], torch.tensor(d["s"]); V = S - a * torch.tensor(d["p"][who]) + b * torch.tensor([float(len(t)) for t in T]); deco = [j for j, t in enumerate(T) if t in usual]; own = [j for j, t in enumerate(T) if t not in usual]; hit, no = [], []
        for q in range(6):
            for i, r in enumerate(d["refs"]):
                j = T.index(r); o = random.Random(q * 1000 + i + seed).sample([x for x in own if x != j], K) + [x for x in deco if x != j]
                for L, out in ((o[1:] + [j], hit), (o, no)): v = V[i, L]; r3 = v.argsort(descending=True)[:3].tolist(); out.append((float(v[r3[0]]), float(v[r3[0]] - v[r3[1]]), L[r3[0]] == j, j in [L[u] for u in r3]))
        return hit, no
    for who in ("動かない口", "別の人3本", "別の人8本"):
        for a, b in ((.7, 0), (.7, .5), (.85, 0), (.85, .5), (1, 0)):
            R = [stats(d, a, b, who, 20) for d in D.values()]; line = f"{who} a={a} b={b}: 1番目 " + "/".join(f"{100 * sum(x[2] for x in h) / len(h):.0f}" for h, _ in R) + " 3番目まで " + "/".join(f"{100 * sum(x[3] for x in h) / len(h):.0f}" for h, _ in R)
            for t in (4, 6, 8, 10, 12): line += f" | >{t} " + "/".join(f"{100 * sum(x[2] and x[0] > t for x in h) / len(h):.0f}({100 * sum(x[0] > t for x in n) / len(n):.0f})" for h, n in R)
            say(line)
        for t, u in ((4, 2), (4, 3), (6, 2), (6, 3), (8, 2), (8, 3)):
            R = [stats(d, .85, 0, who, 20) for d in D.values()]; say(f"   {who} .85/0 合い具合>{t} かつ 2番目との差>{u}: " + "/".join(f"{100 * sum(x[2] and x[0] > t and x[1] > u for x in h) / len(h):.0f}({100 * sum(x[0] > t and x[1] > u for x in n) / len(n):.0f})" for h, n in R))
    # ---- 2. 途中で候補を減らしても、同じ答えになるか
    G = {"短い": [c for c in cutup(va)][:30], "ふつう": cutup(va)[30:60]}; h = lambda t: __import__("hashlib").md5(t.encode()).hexdigest(); few = [c["feats"][0].float() for c in random.Random(1).sample([p for p in z if 45 <= len(p["feats"][0]) <= 90], 4)]
    @torch.no_grad()
    def walk(feats, items, B, gap, u=None, a=.85):          # ページの choose と同じ
        f = feats.float()[None]; e, M = m.encode(f, torch.ones(1, 1, f.shape[1], dtype=torch.long)); live = [((), 0., ())]; done = {}; runs = 0
        while live:
            X = torch.tensor([k.PROMPT + list(q) for q, _, _ in live]); T = X.shape[1]; tm = torch.tril(torch.ones(1, T, T, dtype=torch.long)).expand(len(X), -1, -1); L = (m.decoder(m.tgt_embed(X), e.expand(len(X), -1, -1), M.expand(len(X), -1, -1), tm)[:, -1] @ Q.W.T + Q.b).log_softmax(-1); nx = []; runs += len(X)
            for (q, s, path), l in zip(live, L):
                if q in items: x = s + float(l[at[k.EOT]]); done[items[q]] = (x, path + (x,))
                for i in {y[len(q)] for y in items if y[:len(q)] == q and len(y) > len(q)}: x = s + float(l[at[i]]); nx.append((q + (i,), x, path + (x,)))
            key = lambda y: y[1] - (a * u[y[0]] if u else 0); nx.sort(key=key, reverse=True); live = [y for y in nx[:B] if key(y) > key(nx[0]) - gap] if nx else []
        return done, runs
    texts = list(dict.fromkeys([c["text"] for c in cutup(va)[:60]] + usual)); texts = [t for t in texts if all(i in at for i in k.tok.encode(k.spell(t)))][:104]; items = {tuple(k.tok.encode(k.spell(t))): t for t in texts}; U, F_ = {}, {}
    for f in few:
        for t, (x, path) in walk(f, items, 999, 1e9)[0].items():
            ids = tuple(k.tok.encode(k.spell(t))); F_[t] = F_.get(t, 0) + x / len(few)
            for n in range(len(ids)): U.setdefault(ids[:n + 1], {}).setdefault(id(f), path[n])
    U = {q: sum(v.values()) / len(v) for q, v in U.items()}; say("出やすさ", len(F_)); C = [(c, walk(c["feats"][0], items, 999, 1e9)) for c in cutup(va)[:60:2]]; first = lambda d: max(d, key=lambda t: d[t][0] - .85 * F_[t]); say("全部調べる: 当たり", sum(first(d) == c["text"] for c, (d, _) in C), "/", len(C), "計算", sum(r for _, (_, r) in C) // len(C))
    for B, gap in ((8, 8), (8, 12), (16, 8), (16, 12), (16, 16), (24, 12)):
        E = [walk(c["feats"][0], items, B, gap, U) for c, _ in C]; say(f"{B}個まで・差{gap}まで: 当たり", sum(first(d) == c["text"] for (c, _), (d, _) in zip(C, E)), "全部調べたときと同じ答え", sum(first(d) == first(o) for (_, (o, _)), (d, _) in zip(C, E)), "計算", sum(r for _, r in E) // len(E))
    say("全部おわり")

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
