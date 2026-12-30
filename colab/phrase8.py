"""同じ人が前に言ったときの口の動きを見本にすると、短い言葉がどれだけ当たりやすくなるかを測る（CPUだけ）"""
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
    import collections, torch.nn.functional as F
    # ---- 同じ人が同じ言葉を2回以上言った所を集める。前に言った口の動き（見本）と、いま言った口の動きを直接くらべる
    by = collections.defaultdict(list); [by[c["src"]].append(c) for c in press if far(c["src"]) and c.get("chars")]; J = []
    for src, cs in by.items():
        seen = collections.defaultdict(list)
        for q, c in enumerate(cs):
            ch = c["chars"]; h = [i for i, x in enumerate(ch) if x[3]] + [len(ch)]
            for a in h:
                for b in h:
                    if 4 <= b - a <= 9: seen["".join(x[0] for x in ch[a:b])].append((q, a, b))
        ok, used = [], collections.defaultdict(set)
        for t, w in sorted(seen.items(), key=lambda x: (-min(len(x[1]), 4), -len(x[0]))):      # 重なりのない所だけ
            w = [(q, a, b) for q, a, b in w if not used[q] & set(range(a, b))]
            if len(w) >= 2 and all(i in at for i in k.tok.encode(k.spell(t))) and not any(t in o or o in t for o, _ in ok): ok.append((t, w[:4])); [used[q].update(range(a, b)) for q, a, b in w[:4]]
            if len(ok) == 40: break
        if len(ok) >= 8: J.append((src, {t: [k.crop(cs[q], a, b)["feats"][0].float() for q, a, b in w] for t, w in ok}))
    say("人", len(J), "言葉", [len(p) for _, p in J], list(J[0][1])[:12]); mid = torch.cat([c["feats"][0].float() for c in rnd.sample(cutup(tr), 40)]).mean(0)
    def dtw(D):                                             # 時間の伸び縮みを許した距離（長さで割る）
        n, m_ = D.shape; D = D.tolist(); P = [[1e9] * (m_ + 1) for _ in range(n + 1)]; P[0][0] = 0.
        for a in range(1, n + 1):
            for b in range(1, m_ + 1): d = D[a - 1][b - 1]; P[a][b] = min(P[a - 1][b - 1] + 2 * d, P[a - 1][b] + d, P[a][b - 1] + d)
        return P[n][m_] / (n + m_)
    @torch.no_grad()
    def enc(f): e = m.encode(f[None], torch.ones(1, 1, len(f), dtype=torch.long))[0]; a = m.decoder.layers[0].src_attn.linears; return a[2](e)[0], a[1](e)[0]
    unit = lambda x: F.normalize(x, dim=-1); R = []; same, diff = [], []
    for u, (src, P) in enumerate(J):
        T = list(P); prior = torch.tensor(lips(mid.expand(40, -1), T)); E = {t: [enc(x) for x in v] for t, v in P.items()}
        for w_, name in enumerate(("V", "K")):
            me = torch.cat([x[w_] for v in E.values() for x in v]).mean(0)
            for i, t in enumerate(T):
                q = unit(E[t][-1][w_] - me); d = [min(dtw(1 - q @ unit(z[w_] - me).T) for z in E[o][:-1]) for o in T]
                if w_ == 0: R.append({"y": i, "n": len(T), "fit": (torch.tensor(lips(P[t][-1], T)) - .85 * prior).tolist(), "u": u})
                r = [r for r in R if r["u"] == u][i]; r[name] = d
                if name == "V": same.append(d[i]); diff += d[:i] + d[i + 1:]
        if u % 5 == 4 or u == len(J) - 1:
            S = torch.tensor(same); D_ = torch.tensor(diff); say(u + 1, "人", len(R), "回 / 距離: 同じ言葉", [round(x, 3) for x in S.quantile(torch.tensor([.1, .5, .9])).tolist()], "ちがう言葉", [round(x, 3) for x in D_.quantile(torch.tensor([.01, .1, .5])).tolist()]); base = 100 * sum(max(range(r["n"]), key=lambda j: r["fit"][j]) == r["y"] for r in R) / len(R)
            for name in ("V", "K"):
                for c0 in (.5, .6, .7, .8, .9, 9):
                    line = f"   {name} 線{c0}: "
                    for w in (5, 10, 20, 40):
                        a = b = c = 0
                        for q, r in enumerate(R):
                            rn = random.Random(q); has = [rn.random() < .5 for _ in range(r["n"])]
                            full = [r["fit"][j] + w * max(0, c0 - r[name][j]) for j in range(r["n"])]; a += full.index(max(full)) == r["y"]
                            has[r["y"]] = True; h = [r["fit"][j] + w * max(0, c0 - r[name][j]) * has[j] for j in range(r["n"])]; b += h.index(max(h)) == r["y"]
                            has[r["y"]] = False; h = [r["fit"][j] + w * max(0, c0 - r[name][j]) * has[j] for j in range(r["n"])]; c += h.index(max(h)) == r["y"]
                        line += f" 強さ{w} 全部に見本{100 * a / len(R):.0f}/半分（正解にあり）{100 * b / len(R):.0f}/半分（正解になし）{100 * c / len(R):.0f} |"
                    say(line)
            say(f"   見本なし {base:.0f}%")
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
