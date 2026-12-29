"""一覧が何千・何万文に増えても、口の動きから選べるかを測る（CPUだけ）"""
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
    B2 = Quick(k, m, []); B2.ids, B2.W, B2.b, B2.eot = Q.ids, Q.W, Q.b, Q.eot; z = cutup(tr); mid = torch.cat([c["feats"][0].float() for c in rnd.sample(z, min(40, len(z)))]).mean(0); rnd = random.Random(0)
    def plant(texts):
        root = {}
        for t in texts:
            n = root
            for i in k.tok.encode(k.spell(t)): n = n.setdefault(at[i] if i in at else -1, {})
            n["end"] = t
        root.pop(-1, None); return root
    @torch.no_grad()
    def choose(feats, root, B=24, gap=14., a=.85):
        """一覧の中の文だけを、口の動きの点 − 口を見ないときの点×a の高い順にたどる"""
        h, g = Q.begin(feats), B2.begin(mid.expand(len(feats), -1)); live = [root]; V, I = torch.zeros(1), torch.zeros(1); out = {}; i = 0
        while live:
            lv, li = (h @ Q.W.T + Q.b).log_softmax(-1) + V[:, None], (g @ Q.W.T + Q.b).log_softmax(-1) + I[:, None]; q, w, nd = [], [], []
            for j, n in enumerate(live):
                for y, c in n.items():
                    if y == "end": out[c] = float(lv[j, Q.eot] - a * li[j, Q.eot])
                    elif y != -1: q.append(j); w.append(y); nd.append(c)
            if not q: break
            q, w = torch.tensor(q), torch.tensor(w); x, y = lv[q, w], li[q, w]; s = x - a * y; o = s.argsort(descending=True)[:B]; o = o[s[o] > s[o[0]] - gap]; live = [nd[t] for t in o.tolist()]; V, I, p, nt = x[o], y[o], q[o], Q.ids[w[o]]
            for Z in (Q, B2): Z.C = [(K[p], U[p]) for K, U in Z.C]
            h, g = Q.step(nt, len(k.PROMPT) + i), B2.step(nt, len(k.PROMPT) + i); i += 1
        return sorted(out.items(), key=lambda t: -t[1])
    def head(c): n = rnd.randint(5, 8); f = c["feats"][0]; return c if len(c["text"]) <= 9 else {**c, "text": c["text"][:n], "feats": [f[:round(len(f) * n / len(c["text"])) + 3]]}
    X = cutup(va)[:60]; allp = list(dict.fromkeys(t for t in pool if len(t) >= 5)); G = {"短い文": ([head(c) for c in X], list(dict.fromkeys(t[:rnd.randint(5, 8)] for t in allp))), "ふつうの文": (X, allp)}; say({g: len(b) for g, (_, b) in G.items()})
    for g, (x, other) in G.items():
        rnd.shuffle(other)
        for size in (200, 1000, 4000, 12000):
            if size > len(other) * 1.5: continue
            own = list(dict.fromkeys(c["text"] for c in x)); L = own + [t for t in other if t not in own][:max(0, size - len(own))]; root = plant(L); r1 = r3 = e = n = 0; t0 = time.time(); ex = []
            for c in x:
                r = [t for t, _ in choose(c["feats"][0], root)][:3] or [""]; r1 += r[0] == c["text"]; r3 += c["text"] in r; e += k.cer(c["text"], r[0]); n += len(c["text"])
                if r[0] != c["text"]: ex.append((c["text"], r[0]))
            say(f"{g} 一覧{len(L)}文: 1番目 {100 * r1 / len(x):.0f}% 3番目まで {100 * r3 / len(x):.0f}% / 文字の誤り {100 * e / n:.1f}% / 1文{(time.time() - t0) / len(x):.1f}秒", ex[:4])
        for B, gap in ((8, 10.), (64, 20.)):
            r1 = sum(([t for t, _ in choose(c["feats"][0], root, B, gap)] or [""])[0] == c["text"] for c in x); say(f"   調べる数 {B}（差{gap:.0f}）: 1番目 {100 * r1 / len(x):.0f}%")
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
