"""学習済みモデル → ブラウザ用ONNX（8bit）。 python export.py visual.pth model.pt 出力先"""
import os, sys, json, math, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.environ.get("KUCHI", "."))
import kuchipaku as k
import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType

class Visual(nn.Module):
    """最初の3D畳み込みを、前後2コマを重ねた2D畳み込みに置きかえる（結果は同じ）。入力 (T,15,96,96)"""
    def __init__(s, v):
        super().__init__()
        ls = v.feat_extrator.encoder; c, b = ls[0].conv_block
        def two(conv, bn, w=None):
            w = conv.weight.squeeze(2) if w is None else w
            m = nn.Conv2d(w.shape[1], w.shape[0], w.shape[-1], conv.stride[-1], conv.padding[-1])
            n = nn.BatchNorm2d(w.shape[0]); n.load_state_dict(bn.state_dict())
            m.weight.data = w.contiguous(); m.bias.data = conv.bias.data; return torch.nn.utils.fuse_conv_bn_eval(m.eval(), n.eval())
        s.first = two(c, b, c.weight.permute(0, 2, 1, 3, 4).flatten(1, 2))      # (64, 5コマ×3色, 5, 5)
        s.rest = nn.ModuleList(two(*l.conv_block) for l in ls[1:]); s.res = [l.residual for l in ls[1:]]
        s.v = v; pos = v.hwposition(torch.zeros(1, 128, 24, 24)); s.register_buffer("pos", pos.detach())
    def forward(s, x):
        x = F.relu(s.first(x))
        for c, r in zip(s.rest, s.res): y = c(x); x = F.relu(y + x if r else y)
        x = s.v.encoder(x + s.pos)
        return (x * F.softmax(s.v.pooler(x), 1)).sum(1)

def heads(l, x): return l(x).view(x.shape[0], -1, 12, 64).transpose(1, 2)
def attend(a, q, K, V, mask=None):
    s = q @ K.transpose(-2, -1) / 8.0
    if mask is not None: s = s + mask
    return a.linears[-1]((F.softmax(s, -1) @ V).transpose(1, 2).reshape(q.shape[0], -1, 768))

class Encoder(nn.Module):
    """(1,T,512) → 読み取り側が使う K,V (12層, 2, 1, 12, T, 64)"""
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x):
        x = s.m.src_embed[0](x); x = x + s.m.src_embed[1].pe[:, :x.shape[1]]
        for l in s.m.encoder.layers:
            n = l.sublayer[0].norm(x); a = l.self_attn
            x = x + attend(a, heads(a.linears[0], n), heads(a.linears[1], n), heads(a.linears[2], n))
            x = x + l.feed_forward(l.sublayer[1].norm(x))
        x = s.m.encoder.norm(x)
        return torch.stack([torch.stack([heads(l.src_attn.linears[i], x) for i in (1, 2)]) for l in s.m.decoder.layers])

class Decoder(nn.Module):
    """1文字ぶん進める。past は (12, 2, B, 12, これまでの長さ, 64)"""
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, ids, past, cross):
        L, P = ids.shape[1], past.shape[4]
        x = s.m.tgt_embed[0](ids) + s.m.tgt_embed[1].pe[:, P:P+L]
        mask = torch.triu(torch.full((L, P+L), -1e9), P+1)
        new = []
        for i, l in enumerate(s.m.decoder.layers):
            n = l.sublayer[0].norm(x); a = l.self_attn
            K = torch.cat([past[i, 0], heads(a.linears[1], n)], 2); V = torch.cat([past[i, 1], heads(a.linears[2], n)], 2)
            new.append(torch.stack([K, V]))
            x = x + attend(a, heads(a.linears[0], n), K, V, mask)
            n = l.sublayer[1].norm(x); a = l.src_attn
            x = x + attend(a, heads(a.linears[0], n), cross[i, 0], cross[i, 1])
            x = x + l.feed_forward(l.sublayer[2].norm(x))
        x = s.m.decoder.norm(x[:, -1:])
        return F.log_softmax(s.m.generator.proj(x)[:, 0], -1), torch.stack(new)

def base_of(cache, n=8):
    """よく使う文の「出やすさ」を引くための、関係ない口の動き（特徴量だけ）。いろいろな人から1つずつ選ぶ"""
    import base64, hashlib, numpy as np
    by = {}
    for key, cs in torch.load(cache, weights_only=False)["clips"].items():
        for c in cs:
            for p in k.pieces(c):
                if 45 <= len(p["feats"][0]) <= 90: by.setdefault(c.get("src", key[0]), []).append(p)
    h = lambda t: hashlib.md5(t.encode()).hexdigest(); out = []
    for s in sorted(by, key=h)[:n]:
        f = min(by[s], key=lambda p: h(p["text"]))["feats"][0].float().numpy(); q = float(abs(f).max() / 32767); out.append({"f": base64.b64encode((f / q).round().astype("<i2").tobytes()).decode(), "k": q})
    return out

def usual_of(m, base, texts):
    """口の動きと関係ない「出やすさ」。文ごとに、1つ目の文字番号から順に足した対数の確率（最後は文の終わりまで）。int16、1/50きざみ"""
    import base64, numpy as np
    I = [k.tok.encode(k.spell(k.clean(t))) + [k.EOT] for t in texts]; S = [np.zeros(len(i)) for i in I]; order = sorted(range(len(I)), key=lambda i: len(I[i])); n0 = len(k.PROMPT)
    with torch.no_grad():
        for b in base:
            f = torch.from_numpy(np.frombuffer(base64.b64decode(b["f"]), "<i2").astype(np.float32) * b["k"]).reshape(1, -1, 512); e, M = m.encode(f, torch.ones(1, 1, f.shape[1], dtype=torch.long))
            for a in range(0, len(order), 64):
                q = order[a:a + 64]; L = max(len(I[i]) for i in q); X = torch.tensor([k.PROMPT + I[i][:-1] + [k.EOT] * (L - len(I[i])) for i in q]); T = X.shape[1]; tm = torch.tril(torch.ones(1, T, T, dtype=torch.long)).expand(len(q), -1, -1)
                h = m.decoder(m.tgt_embed(X), e.expand(len(q), -1, -1), M.expand(len(q), -1, -1), tm)[:, n0 - 1:]; Y = torch.tensor([I[i] + [0] * (L - len(I[i])) for i in q]); p = torch.cat([m.generator.proj(x).log_softmax(-1).gather(1, y[:, None])[:, 0][None] for x, y in zip(h, Y)]).numpy()
                for j, i in enumerate(q): S[i] += np.cumsum(p[j, :len(I[i])]) / len(base)
    return np.concatenate(S).clip(-650, 0).__mul__(50).round().astype("<i2").tobytes()

def main(vis, mod, out, cache=None, phrases=None, prior=None):
    os.makedirs(out, exist_ok=True); k.DEV = "cpu"
    v = Visual(k.load_visual(vis)).eval(); m = k.load_reader(mod).float().eval()
    T = 20; x = torch.rand(T, 15, 96, 96); f = torch.randn(1, T, 512)
    with torch.no_grad():
        c = Encoder(m)(f); ids = torch.tensor([[50258, 50266, 50359, 50363]]); past = torch.zeros(12, 2, 1, 12, 0, 64)
        jobs = [("visual", v, (x,), ["frames"], ["feats"], {"frames": {0: "T"}, "feats": {0: "T"}}),
                ("encoder", Encoder(m).eval(), (f,), ["feats"], ["cross"], {"feats": {1: "T"}, "cross": {4: "T"}}),
                ("decoder", Decoder(m).eval(), (ids, torch.zeros(12, 2, 1, 12, 3, 64), c), ["ids", "past", "cross"], ["logp", "present"],
                 {"ids": {0: "B", 1: "L"}, "past": {2: "B", 4: "P"}, "cross": {4: "T"}, "logp": {0: "B"}, "present": {2: "B", 4: "N"}})]
        for name, net, args, i, o, dyn in jobs:
            p = f"{out}/{name}_f32.onnx"
            torch.onnx.export(net, args, p, input_names=i, output_names=o, dynamic_axes=dyn, opset_version=17, dynamo=False)
            if name == "visual": os.replace(p, f"{out}/{name}.onnx"); continue      # 目の部分は小さいので元の精度のまま
            quantize_dynamic(p, f"{out}/{name}.onnx", weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gather"], per_channel=True)
            os.remove(p)
    # ブラウザで少しずつ読めるように分割し、一覧を作る
    import base64, hashlib, numpy as np, onnxruntime as ort
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]            # GPT-2方式の「文字 → バイト」表
    back = {chr(b): b for b in keep}; back.update({chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in keep)})
    tk = [base64.b64encode(bytes(back[c] for c in t)).decode() for t in k.tok.tokenizer.convert_ids_to_tokens(range(50257))]
    open(f"{out}/tokens.json", "w").write(json.dumps(tk))
    x = ((np.arange(8*5*96*96*3) * 37 % 256) / 255).astype(np.float32).reshape(8, 15, 96, 96)
    test = ort.InferenceSession(f"{out}/visual.onnx").run(None, {"frames": x})[0].ravel().round(5).tolist()
    shift = None; files, h = {}, hashlib.sha256(); base = base_of(cache) if cache and os.path.exists(cache) else None; names = ["tokens", "visual", "encoder", "decoder"]
    if base and phrases and os.path.exists(phrases):                        # はじめから入れておく文と、その出やすさ
        t = open(phrases, encoding="utf-8").read(); open(f"{out}/phrases.txt", "w", encoding="utf-8").write(t); rows = [x for x in t.split("\n") if x]; u = usual_of(m, base, rows); names += ["phrases", "usual"]
        if prior and os.path.exists(prior):                                 # 出やすさは学習前のモデルで計算したほうが当たる（12/30 の試験）。端末は新しいモデルで計算するので、平均のずれも渡す
            new, u = u, usual_of(k.load_reader(prior).float().eval(), base, rows); d = (np.frombuffer(new, "<i2").astype(float) - np.frombuffer(u, "<i2")) / 50; by, at = {}, 0
            for x in rows:
                for i in range(len(k.tok.encode(k.spell(k.clean(x)))) + 1): by.setdefault(i, []).append(d[at]); at += 1
            shift = [round(float(np.mean(by[i])), 2) for i in sorted(by)]; print("出やすさのずれ", shift)
        open(f"{out}/usual.bin", "wb").write(u)
    for name in names:
        src = f"{out}/{name}" + {"tokens": ".json", "phrases": ".txt", "usual": ".bin"}.get(name, ".onnx"); b = open(src, "rb").read(); h.update(b); parts = []
        for i in range(0, len(b), 48 * 2**20):
            parts.append(f"{name}.{i // (48 * 2**20)}.bin"); open(f"{out}/{parts[-1]}", "wb").write(b[i:i + 48 * 2**20])
        files[name] = {"bytes": len(b), "parts": parts}; os.remove(src)
    json.dump({"version": h.hexdigest()[:12], "framing": k.FRAMING, "prompt": k.PROMPT, "eot": k.EOT, "files": files, "test": test, "base": base, "shift": shift}, open(f"{out}/meta.json", "w"))
    print("合計", sum(f["bytes"] for f in files.values()) // 2**20, "MB")

if __name__ == "__main__": main(*sys.argv[1:7])
