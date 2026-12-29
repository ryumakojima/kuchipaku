"""決まった文の一覧（よく使う文）から選ぶやり方だと、どれだけ当たるかを測る（CPUだけ）。一覧にない文を話したときに、まちがって一覧から選ぶ割合も測る"""
import glob, json, math, os, random, subprocess, sys, tarfile, time
FILES = __FILES__
W = os.environ.setdefault("KUCHI", "/tmp/kuchi"); INPUT = os.environ.get("INPUT", "/kaggle/input"); OUT = os.environ.get("OUT", "/kaggle/working"); os.environ.setdefault("MULTIVSR", f"{W}/multivsr"); T0 = time.time()
os.makedirs(W, exist_ok=True); sh = lambda c: subprocess.run(c, shell=True, check=True); say = lambda *a: print(f"[{(time.time() - T0) / 60:.0f}分]", *a, flush=True)
for n, c in FILES.items(): open(f"{W}/{n}", "w", encoding="utf-8").write(c)
MORE = int(os.environ.get("MORE", 120))          # 一覧に混ぜる、関係ない文の数

def main():
    sh(f"{sys.executable} -m pip install -q openai-whisper einops linear-attention-transformer==0.19.1"); sh(f"[ -d {W}/multivsr ] || git clone -q --depth 1 https://github.com/Sindhu-Hegde/multivsr {W}/multivsr")
    with tarfile.open(max([f for f in glob.glob(f"{INPUT}/**/kuchipaku_state.bin", recursive=True) if "kuchipaku-n" not in f], key=os.path.getmtime)) as t: t.extractall(W, filter="data")
    sys.path.insert(0, W); import torch, kuchipaku as k
    B = f"{W}/data"; who = k.load_others(f"{B}/collect/clips.csv"); cache = torch.load(f"{B}/cache/clips.pt", weights_only=False); yt = [{**c, "src": who[a[0]]} for a, cs in cache["clips"].items() if who.get(a[0], "").startswith("http") for c in cs]
    press = torch.load(glob.glob(f"{INPUT}/**/long.pt", recursive=True)[0], weights_only=False); far = lambda s: int(__import__("hashlib").md5(s.encode()).hexdigest(), 16) % 8 == 0
    tr, va = k.split(yt); cutup = lambda cs: [p for c in cs for p in k.pieces(c)]; rnd = random.Random(0)
    val = {"YouTubeの人": cutup(va), "会見の人": rnd.sample(P := cutup([c for c in press if far(c["src"])]), min(120, len(P)))}; pool = [p["text"] for p in cutup(tr + [c for c in press if not far(c["src"])]) if len(p["text"]) >= 4]
    m = k.load_reader(f"{B}/model.pt").eval(); Q = Quick(k, m, [c["text"] for c in yt + press + cutup(yt + press)]); at = {int(t): i for i, t in enumerate(Q.ids)}; say({g: len(x) for g, x in val.items()}, "文字の種類", len(Q.ids)); D = {}
    @torch.no_grad()
    def lips(feats, texts):                                 # この口の動きで、それぞれの文が書かれる確からしさ（対数）
        f = feats.float()[None]; e, M = m.encode(f, torch.ones(1, 1, f.shape[1], dtype=torch.long)); out = [0.] * len(texts); I = [k.tok.encode(k.spell(t)) + [k.EOT] for t in texts]; order = sorted(range(len(I)), key=lambda i: len(I[i])); n0 = len(k.PROMPT)
        for a in range(0, len(order), 32):
            b = order[a:a + 32]; L = max(len(I[i]) for i in b); X = torch.tensor([k.PROMPT + I[i][:-1] + [k.EOT] * (L - len(I[i])) for i in b]); T = X.shape[1]; tm = torch.tril(torch.ones(1, T, T, dtype=torch.long)).expand(len(b), -1, -1)
            h = m.decoder(m.tgt_embed(X), e.expand(len(b), -1, -1), M.expand(len(b), -1, -1), tm)[:, n0 - 1:]; p = (h @ Q.W.T + Q.b).log_softmax(-1)
            for j, i in enumerate(b): out[i] = sum(float(p[j, q, at[t]]) for q, t in enumerate(I[i]))
        return out
    for g, x in val.items():
        own = list(dict.fromkeys(c["text"] for c in x)); texts = own + [t for t in dict.fromkeys(rnd.sample(pool, min(len(pool), MORE * 2))) if t not in own][:MORE]; rows = []
        for i, c in enumerate(x):
            free = Q.read(c["feats"][0], 6); h = next(iter(free)); rows.append({"ref": c["text"], "free": h, "best": max(free.values()), "s": lips(c["feats"][0], texts)})
            if i % 20 == 0: say(g, i, "/", len(x), "一覧", len(texts))
        D[g] = {"texts": texts, "rows": rows}; json.dump(D, open(f"{OUT}/phrase.json", "w"), ensure_ascii=False); report(g, texts, rows, k)
    say("全部おわり")

def report(g, texts, rows, k):
    """一覧の大きさごとに、1番目・3番目までに正解が入る割合。ふだんの出やすさを引く強さは、半分で決めて残り半分で測る"""
    n, T = len(rows), len(texts); at = {t: i for i, t in enumerate(texts)}; mean = [sum(r["s"][j] for r in rows if r["ref"] != texts[j]) / max(1, sum(r["ref"] != texts[j] for r in rows)) for j in range(T)]; grid = [(a, b) for a in (0, .3, .5, .7, .85, 1) for b in (0, .5, 1, 2)]
    def run(rs, w, K, seed, hit=True):
        rnd = random.Random(seed); out = []
        for r in rs:
            j = at[r["ref"]]; o = rnd.sample([i for i in range(T) if i != j], min(K, T) - 1 if hit else min(K, T - 1)) + ([j] if hit else []); o.sort(key=lambda i: -(r["s"][i] - w[0] * mean[i] + w[1] * len(texts[i]))); out.append((o.index(j) if hit else -1, r["s"][o[0]] - r["best"], r, texts[o[0]]))
        return out
    A, B = rows[::2], rows[1::2]
    for K in (10, 30, 100, T):
        if K > T: continue
        top = lambda rs, w: sum(z[0] == 0 for q in range(5) for z in run(rs, w, K, q)); wa, wb = (max(grid, key=lambda w: top(z, w)) for z in (A, B)); z = [y for q in range(5) for y in run(A, wb, K, q) + run(B, wa, K, q)]; no = [y for q in range(5) for y in run(A, wb, K, q, False) + run(B, wa, K, q, False)]
        long = [y for y in z if len(y[2]["ref"]) >= 8]; say(f"{g} 一覧{K}文: 1番目が正解 {100 * sum(y[0] == 0 for y in z) / len(z):.0f}% / 3番目までに {100 * sum(y[0] < 3 for y in z) / len(z):.0f}%  （8文字以上だけ {100 * sum(y[0] == 0 for y in long) / max(1, len(long)):.0f}%）  強さ {wa} {wb}")
        say("   一覧から選ぶ条件ごとの、一覧の文を当てる割合 / 一覧にない文をまちがって一覧にする割合: " + "  ".join(f"{d}: {100 * sum(y[0] == 0 and y[1] > -d for y in z) / len(z):.0f}/{100 * sum(y[1] > -d for y in no) / len(no):.0f}" for d in (0, 2, 4, 6, 8, 12)))
    say(f"{g} 自由に読んだとき: 誤り {100 * sum(k.cer(r['ref'], r['free']) for r in rows) / sum(len(r['ref']) for r in rows):.1f}% / 1文まるごと正解 {100 * sum(r['ref'] == r['free'] for r in rows) / n:.0f}%")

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
