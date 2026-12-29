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
    z = cutup(tr); some = [c["feats"][0].float() for c in rnd.sample(z, min(40, len(z)))]; mid = torch.cat(some).mean(0); usual = [k.clean(t) for t in USUAL.split()]
    def short(c):                                           # 会見の人: 単語の切れ目で、4〜8文字だけを切り出す
        ch = c.get("chars") or []; h = [i for i, x in enumerate(ch) if x[3]] + [len(ch)]; ok = [(i, j) for i in h for j in h if 4 <= j - i <= 8]; ok = [q for q in ok if len(k.crop(c, *q)["feats"][0]) >= 12]; return k.crop(c, *rnd.choice(ok)) if ok else None
    def head(c):                                            # YouTubeの人: 1文字ごとの時刻がないので、文のはじめの5〜8文字を、長さの割合で切り出す
        n = rnd.randint(5, 8); f = c["feats"][0]; return c if len(c["text"]) <= 9 else {**c, "text": c["text"][:n], "feats": [f[:round(len(f) * n / len(c["text"])) + 3]]}
    Z = [c for c in press if far(c["src"])]; G = {"短い文・YouTubeの人": [head(c) for c in cutup(va)[:MORE]], "短い文・会見の人": [p for c in rnd.sample(Z, min(len(Z), MORE)) if (p := short(c))][:MORE // 2], "ふつうの文・YouTubeの人": cutup(va)[:MORE]}
    for g, x in G.items():
        T = list(dict.fromkeys([c["text"] for c in x] + usual)); T = [t for t in T if all(i in at for i in k.tok.encode(k.spell(t)))]; idx = {t: i for i, t in enumerate(T)}; x = [c for c in x if c["text"] in idx]; n = len(x)
        if not n: say(g, "なし"); continue
        own = torch.tensor([[c["text"] == t for t in T] for c in x]); deco = torch.tensor([t in usual for t in T])
        P = {"引かない": torch.zeros(len(T)), "動かない口": torch.tensor(lips(mid.expand(40, -1), T))}; A = torch.tensor([lips(f, T) for f in some[:8]]); P["別の人3本"], P["別の人8本"] = A[:3].mean(0), A.mean(0); S, free = [], []; say(g, n, "一覧", len(T))
        for i, c in enumerate(x):
            f = Q.read(c["feats"][0], 6); free.append((max(f.values()), next(iter(f)))); S.append(lips(c["feats"][0], T))
            if i % 20 == 0: say(g, i)
        S = torch.tensor(S); P["ほかの全部"] = (S * ~own).sum(0) / (~own).sum(0); size = torch.tensor([float(len(t)) for t in T]); ref = [idx[c["text"]] for c in x]; grid = [(a, b) for a in (0, .3, .5, .6, .7, .85, 1) for b in (0, .5, 1, 1.5, 2, 3)]; fs = torch.tensor([q for q, _ in free]); fl = torch.tensor([float(len(q)) for _, q in free])
        json.dump({"texts": T, "refs": [c["text"] for c in x], "s": S.tolist(), "free": free, "p": {q: v.tolist() for q, v in P.items()}, "frames": [len(c["feats"][0]) for c in x]}, open(f"{OUT}/phrase_{len(g)}.json", "w"), ensure_ascii=False)
        say(f"{g} 自由に読んだとき: 誤り {100 * sum(k.cer(c['text'], q) for c, (_, q) in zip(x, free)) / sum(len(c['text']) for c in x):.1f}% / まるごと正解 {100 * sum(c['text'] == q for c, (_, q) in zip(x, free)) / n:.0f}%")
        for name, p in P.items():
            for K in (30, 100):
                sets = [[random.Random(q * 1000 + i).sample([j for j in range(len(T)) if j != ref[i]], min(K, len(T) - 1)) for i in range(n)] for q in range(6)]
                def run(w, hit):
                    V = S - w[0] * p + w[1] * size; out = []
                    for q in range(6):
                        for i in range(n):
                            o = sets[q][i][:-1] + [ref[i]] if hit else sets[q][i]; v = V[i, o]; r = v.argsort(descending=True)[:3].tolist(); b = o[r[0]]; out.append((i, b == ref[i], ref[i] in [o[u] for u in r], float(S[i, b] - fs[i]), float(v[r[0]]), float(v[r[0]] / size[b]), float(v[r[0]] - v[r[1]]), float((S[i, b] - fs[i]) / size[b])))
                    return out
                res = {w: run(w, True) for w in (grid if name != "引かない" else [w for w in grid if w[0] == 0])}; best = [max(res, key=lambda w: sum(o[1] for o in res[w] if o[0] % 2 == h)) for h in (0, 1)]; z = [o for h in (0, 1) for o in res[best[h]] if o[0] % 2 != h]
                say(f"{g} {name} 一覧{K}: 1番目 {100 * sum(o[1] for o in z) / len(z):.0f}% 3番目まで {100 * sum(o[2] for o in z) / len(z):.0f}% 強さ {best}")
                if K == 100: say("     文字数ごとの当たり: " + "  ".join(f"{a}〜{b - 1}字 {100 * sum(o[1] for o in y) / len(y):.0f}%（{len(y) // 6}文）" for a, b in ((1, 6), (6, 8), (8, 11), (11, 30)) if (y := [o for o in z if a <= size[ref[o[0]]] < b])))
                if K == 30:                                 # 一覧にない文を話したときに、まちがって一覧から選ぶ割合を5%・10%にそろえて、一覧の文を当てる割合を見る
                    w = best[0]; a, b = res[w], run(w, False)
                    for q, what in ((3, "自由との差"), (7, "自由との差/文字"), (4, "合い具合"), (5, "合い具合/文字"), (6, "2番目との差")):
                        r = sorted((o[q] for o in b), reverse=True); th = [r[int(len(r) * y)] for y in (.05, .1, .2)]; say(f"     {what}: まちがい5/10/20%のとき、当てる " + " / ".join(f"{100 * sum(o[1] and o[q] > t for o in a) / len(a):.0f}%（{t:.1f}）" for t in th))
        w = (.7, .5); V = S - w[0] * P["別の人8本"] + w[1] * size; hit = [int(V[i][deco].argmax()) for i in range(n)]; say(f"{g} はじめから入れておく文だけの一覧で、選ばれがちな文:", __import__("collections").Counter([t for t, d in zip(T, deco) if d][h] for h in hit).most_common(6))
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
