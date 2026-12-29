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
    old = json.load(open(glob.glob(f"{INPUT}/**/phrase.json", recursive=True)[0], encoding="utf-8")); z = cutup(tr); some = [c["feats"][0].float() for c in rnd.sample(z, min(40, len(z)))]; mid = torch.cat(some).mean(0)
    for g, d in old.items():
        T, rows = d["texts"], d["rows"]; n = len(rows); at2 = {t: i for i, t in enumerate(T)}; S = torch.tensor([r["s"] for r in rows]); own = torch.tensor([[r["ref"] == t for t in T] for r in rows]); P = {"引かない": torch.zeros(len(T)), "ほかの全部": (S * ~own).sum(0) / (~own).sum(0)}
        P["動かない口"] = torch.tensor(lips(mid.expand(50, -1), T)); say("動かない口")
        for q in (3, 8): P[f"別の人{q}本"] = torch.tensor([lips(f, T) for f in some[:q]]).mean(0); say(f"別の人{q}本")
        size = torch.tensor([float(len(t)) for t in T]); free = torch.tensor([r["best"] for r in rows]); ref = [at2[r["ref"]] for r in rows]; grid = [(a, b) for a in (0, .3, .5, .7, .85, 1) for b in (0, .5, 1, 1.5, 2, 3)]
        for name, p in P.items():
            for K in (30, 60, 120):
                sets = [[(rnd := random.Random(q * 1000 + i)).sample([j for j in range(len(T)) if j != ref[i]], K) for i in range(n)] for q in range(6)]
                def run(w, hit):                            # それぞれ: 当たったか、3番目までか、選んだ文の合い具合（自由に読んだ文との差）
                    V = S - w[0] * p + w[1] * size; out = []
                    for q in range(6):
                        for i in range(n):
                            o = sets[q][i][:K - 1] + [ref[i]] if hit else sets[q][i]; v = V[i, o]; z = v.argsort(descending=True)[:3].tolist(); b = o[z[0]]; out.append((i, b == ref[i], ref[i] in [o[u] for u in z], float(S[i, b] - free[i]), float(V[i, b])))
                    return out
                res = {w: run(w, True) for w in (grid if name != "引かない" else [w for w in grid if w[0] == 0])}; best = [max(res, key=lambda w: sum(o[1] for o in res[w] if o[0] % 2 == h)) for h in (0, 1)]; z = [o for h in (0, 1) for o in res[best[h]] if o[0] % 2 != h]
                say(f"{g} {name} 一覧{K}: 1番目 {100 * sum(o[1] for o in z) / len(z):.0f}% 3番目まで {100 * sum(o[2] for o in z) / len(z):.0f}% 強さ {best}")
                if K == 60:
                    w = best[0]; a, b = res[w], run(w, False); say("     自由に読んだ文との差が -d より上なら一覧から選ぶ。当てる / まちがって選ぶ: " + "  ".join(f"d={d}: {100 * sum(o[1] and o[3] > -d for o in a) / len(a):.0f}/{100 * sum(o[3] > -d for o in b) / len(b):.0f}" for d in (-2, 0, 1, 2, 3, 4, 6, 8, 10)))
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
