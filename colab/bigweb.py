"""大型モデル（AVista large を日本語の口の映像で学習し直したもの）→ ブラウザ用ONNX（8bit）。KaggleのCPU。出力は b/（ページが読む形）
入り口は colab/mouth.py と同じ 88×88 の白黒の口元、前後2コマずつ重ねて5枚。ブラウザの顔検出（BlazeFace）から口元の枠を出す係数も、本物の映像で合わせる"""
import base64, glob, hashlib, json, math, os, random, re, subprocess, sys, tarfile, time
FILES = __FILES__; SLOT = "__SLOT__"; INPUT = os.environ.get("INPUT", "/kaggle/input"); OUT = os.environ.get("OUT", "/kaggle/working"); W = os.environ.get("WORK", "/tmp/bw"); B = f"{OUT}/b"; T0 = time.time(); say = lambda *a: print(f"[{(time.time() - T0) / 60:.0f}分]", *a, flush=True)
if __name__ == "__main__" and not os.environ.get("NOSETUP"): subprocess.run(f"{sys.executable} -m pip install -q 'transformers==4.53.3' einops mediapipe python_speech_features librosa deepspeed sentencepiece onnx onnx_ir onnxruntime", shell=True, check=True)
import torch, torch.nn as nn, torch.nn.functional as F
HOLD = re.compile("高木 豊|i☆Ris|崇城|Sojo|Harada|matvlive|マイナビ")

def cer(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1): p, d[j] = d[j], min(d[j] + 1, d[j-1] + 1, p + (x != y))
    return d[-1]

class Visual(nn.Module):
    """3Dの畳み込みを、5枚重ねた2Dの畳み込みに置きかえる（結果は同じ）。(N,5,88,88) → (N,D)"""
    def __init__(s, v):
        super().__init__(); c, b, r, _ = v.resnet.frontend3D; n = c.out_channels; two = nn.Conv2d(5, n, 7, 2, 3, bias=False); two.weight.data = c.weight.data.squeeze(1).contiguous(); bn = nn.BatchNorm2d(n); bn.load_state_dict(b.state_dict()); s.first = nn.Sequential(two, bn, r, nn.MaxPool2d(3, 2, 1)); s.trunk, s.proj = v.resnet.trunk, v.proj
    def forward(s, x):
        x = s.first(x); t = s.trunk
        for l in (t.layer1, t.layer2, t.layer3, t.layer4): x = l(x)
        return s.proj(x.mean((2, 3)))

def heads(l, x, H): return l(x).view(x.shape[0], -1, H, l.out_features // H).transpose(1, 2)
def attend(out, q, K, V, mask=None):
    s = q @ K.transpose(-2, -1) * q.shape[-1] ** -.5
    if mask is not None: s = s + mask
    y = (F.softmax(s, -1) @ V).transpose(1, 2); return out(y.reshape(y.shape[0], -1, out.in_features))

class Encoder(nn.Module):
    """(1,T,D) → 読み取り側が使う K,V (層, 2, 1, H, T, d)"""
    def __init__(s, m):
        super().__init__(); s.a, s.d = m.avhubert, m.decoder; s.H, s.h = m.config.encoder_attention_heads, m.config.decoder_attention_heads; s.stable = m.config.do_stable_layer_norm
    def forward(s, x):
        a = s.a; x = torch.cat([torch.zeros_like(x), x], -1) if a.config.modality_fuse == "concat" else x; x = a.layer_norm(x); x = a.post_extract_proj(x) if a.post_extract_proj is not None else x; e = a.encoder; x = x + e.pos_conv_embed(x)
        if not s.stable: x = e.layer_norm(x)
        for l in e.layers:
            t = l.attention; n = l.layer_norm(x) if s.stable else x; x = x + attend(t.out_proj, heads(t.q_proj, n, s.H), heads(t.k_proj, n, s.H), heads(t.v_proj, n, s.H))
            if s.stable: x = x + l.feed_forward(l.final_layer_norm(x))
            else: x = l.layer_norm(x); x = l.final_layer_norm(x + l.feed_forward(x))
        if s.stable: x = e.layer_norm(x)
        return torch.stack([torch.stack([heads(l.encoder_attn.k_proj, x, s.h), heads(l.encoder_attn.v_proj, x, s.h)]) for l in s.d.layers])

class Decoder(nn.Module):
    """1文字ぶん進める。past は (層, 2, B, H, これまでの長さ, d)"""
    def __init__(s, m):
        super().__init__(); s.m, s.h, s.stable = m, m.config.decoder_attention_heads, m.config.do_stable_layer_norm; p = m.decoder.pos_embed; s.register_buffer("pos", (p.weight if hasattr(p, "weight") else p.position_embeddings).detach()[:512].clone())
    def forward(s, ids, past, cross):
        L, P = ids.shape[1], past.shape[4]; x = s.m.embed_tokens(ids) + s.pos[P:P + L]; mask = torch.triu(torch.full((L, P + L), -1e9), P + 1); new = []
        for i, l in enumerate(s.m.decoder.layers):
            a, c = l.attention, l.encoder_attn; n = l.layer_norm(x) if s.stable else x; K, V = torch.cat([past[i, 0], heads(a.k_proj, n, s.h)], 2), torch.cat([past[i, 1], heads(a.v_proj, n, s.h)], 2); new.append(torch.stack([K, V])); x = x + attend(a.out_proj, heads(a.q_proj, n, s.h), K, V, mask)
            if not s.stable: x = l.layer_norm(x)
            n = l.encoder_layer_norm(x) if s.stable else x; x = x + attend(c.out_proj, heads(c.q_proj, n, s.h), cross[i, 0], cross[i, 1])
            if s.stable: x = x + l.feed_forward(l.final_layer_norm(x))
            else: x = l.encoder_layer_norm(x); x = l.final_layer_norm(x + l.feed_forward(x))
        x = s.m.decoder.layer_norm(x)[:, -1]; w = s.m.embed_tokens.weight if s.m.config.share_decoder_input_output_embed else s.m.lm_head.weight
        return F.log_softmax(F.linear(x, w), -1), torch.stack(new)

def export(m, prompt, out):
    """3つに分けて書き出す → 大きさの一覧"""
    from onnxruntime.quantization import quantize_dynamic, QuantType
    from torch.nn.utils import parametrize
    os.makedirs(out, exist_ok=True); m = m.float().eval()
    for x in m.modules():
        if parametrize.is_parametrized(x): [parametrize.remove_parametrizations(x, n) for n in list(x.parametrizations)]
    c = m.config; V, E, D = Visual(m.avhubert.feature_extractor_video).eval(), Encoder(m).eval(), Decoder(m).eval(); f = torch.randn(1, 20, c.encoder_embed_dim); shape = (len(m.decoder.layers), 2, 1, c.decoder_attention_heads, 0, c.decoder_embed_dim // c.decoder_attention_heads)
    with torch.no_grad():
        cr = E(f); past = torch.zeros(*shape[:4], 3, shape[5])
        for name, net, args, i, o, dyn in (("visual", V, (torch.rand(8, 5, 88, 88),), ["frames"], ["feats"], {"frames": {0: "T"}, "feats": {0: "T"}}), ("encoder", E, (f,), ["feats"], ["cross"], {"feats": {1: "T"}, "cross": {4: "T"}}), ("decoder", D, (torch.tensor([[prompt, prompt]]), past, cr), ["ids", "past", "cross"], ["logp", "present"], {"ids": {0: "B", 1: "L"}, "past": {2: "B", 4: "P"}, "cross": {4: "T"}, "logp": {0: "B"}, "present": {2: "B", 4: "N"}})):
            p = f"{out}/{name}_f32.onnx"; torch.onnx.export(net, args, p, input_names=i, output_names=o, dynamic_axes=dyn, opset_version=17, dynamo=False)
            if name == "visual": os.replace(p, f"{out}/{name}.onnx"); continue
            if "4" in SLOT:                                       # 4ビット版。大きさとメモリが半分くらいになる
                import onnx; from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer as N4
                q = N4(onnx.load(p), block_size=32, is_symmetric=True, accuracy_level=4); q.process(); q.model.save_model_to_file(f"{out}/{name}.onnx"); del q; os.remove(p); say("書き出した（4ビット）", name); continue
            quantize_dynamic(p, f"{out}/{name}.onnx", weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gather"], per_channel=True); os.remove(p); say("書き出した", name)
    return shape, c.encoder_embed_dim

def stack5(v):
    """(T,88,88) の uint8 → (T,5,88,88)"""
    x = (v.float() / 255 - .421) / .165; x = torch.cat([torch.zeros(2, 88, 88), x, torch.zeros(2, 88, 88)]); return x.unfold(0, 5, 1).permute(0, 3, 1, 2).contiguous()

def reader(out, bos, eos, shape):
    """書き出したONNXで読む（欲ばり法）。ブラウザと同じ計算"""
    import numpy as np, onnxruntime as ort
    o = ort.SessionOptions(); o.intra_op_num_threads = 4; S = {n: ort.InferenceSession(f"{out}/{n}.onnx", o, providers=["CPUExecutionProvider"]) for n in ("visual", "encoder", "decoder")}; took = dict.fromkeys(S, 0.)
    def go(n, x): t = time.time(); r = S[n].run(None, x); took[n] += time.time() - t; return r
    def read(v, most=40):
        c = go("encoder", {"feats": go("visual", {"frames": stack5(v).numpy()})[0][None]})[0]; past = np.zeros(shape, np.float32); ids, q = np.array([[bos]], np.int64), []
        for _ in range(most):
            p, past = go("decoder", {"ids": ids, "past": past, "cross": c}); i = int(p[0].argmax())
            if i == eos: break
            q.append(i); ids = np.array([[i]], np.int64)
        return q
    return read, took

def pack(out, tk, prompt, eos, shape, feat, frame):
    """48MBずつに分けて、一覧（meta.json）を作る"""
    import numpy as np, onnxruntime as ort
    P = tk.convert_ids_to_tokens(range(len(tk))); sp = set(tk.all_special_ids); ids = [base64.b64encode(("" if i in sp or re.fullmatch(r"<.*>", t or "<>") else t.replace("▁", "")).encode()).decode() for i, t in enumerate(P)]; open(f"{out}/tokens.json", "w").write(json.dumps(ids))
    x = ((np.arange(8 * 5 * 88 * 88) * 37 % 256) / 255).astype(np.float32).reshape(8, 5, 88, 88); test = ort.InferenceSession(f"{out}/visual.onnx").run(None, {"frames": x})[0].ravel().round(4).tolist(); files, h = {}, hashlib.sha256()
    for n in ("tokens", "visual", "encoder", "decoder"):
        src = f"{out}/{n}" + (".json" if n == "tokens" else ".onnx"); b = open(src, "rb").read(); h.update(b); parts = []
        for i in range(0, len(b), 48 * 2**20): parts.append(f"{n}.{i // (48 * 2**20)}.bin"); open(f"{out}/{parts[-1]}", "wb").write(b[i:i + 48 * 2**20])
        files[n] = {"bytes": len(b), "parts": parts}; os.remove(src)
    json.dump({"version": h.hexdigest()[:12], "kind": "av", "shape": shape, "feat": feat, "vocab": len(P), "frame": frame, "prompt": [prompt], "eot": eos, "files": files, "test": test}, open(f"{out}/meta.json", "w")); say("大きさ", {k: f"{v['bytes'] / 2**20:.0f}MB" for k, v in files.items()})

def fit_frame():
    """ページの顔検出が出す枠（中心 x,y・半径 s・口 mx,my）から、学習で使った口元の枠を出す係数。half = a*s, cx = mx + b*(x-mx), cy = my + c*s + d*(y-my)"""
    import cv2, mediapipe as M, numpy as np, onnxruntime as ort
    R = f"{W}/repo"; subprocess.run(f"git clone -q --depth 1 https://github.com/ryumakojima/kuchipaku {R}; wget -q -O {W}/face.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task", shell=True)
    bf = ort.InferenceSession(f"{R}/web/lib/face.onnx"); O = M.tasks.vision; lm = O.FaceLandmarker.create_from_options(O.FaceLandmarkerOptions(base_options=M.tasks.BaseOptions(model_asset_path=f"{W}/face.task"), running_mode=O.RunningMode.IMAGE, num_faces=1)); A = np.array([((x + .5) / g * 128, (y + .5) / g * 128) for g, n in ((16, 2), (8, 6)) for y in range(g) for x in range(g) for _ in range(n)])
    def blaze(x):
        H, Wd = x.shape[:2]; k = max(Wd, H) / 128; ox, oy = (128 - Wd / k) / 2, (128 - H / k) / 2; im = np.zeros((128, 128, 3), np.uint8); q = cv2.resize(x, (round(Wd / k), round(H / k)), interpolation=cv2.INTER_AREA); im[int(oy):int(oy) + q.shape[0], int(ox):int(ox) + q.shape[1]] = q
        r = dict(zip([o.name for o in bf.get_outputs()], bf.run(None, {"input": (im / 127.5 - 1).astype(np.float32)[None]}))); c, g = r["classificators"].ravel(), r["regressors"].reshape(896, 16); b = c.argmax()
        if c[b] < .4: return None
        n = (c > 0) & (np.abs(A - A[b]).max(1) < 19.2); p = 1 / (1 + np.exp(-c[n])); z = g[n]; bx, by, bw, mx, my = [(p * v).sum() / p.sum() for v in (z[:, 0] + A[n, 0], z[:, 1] + A[n, 1], z[:, 2], z[:, 10] + A[n, 0], z[:, 11] + A[n, 1])]
        return (bx - ox) * k, (by - oy - .116 * bw) * k, .561 * bw * k, (mx - ox) * k, (my - oy) * k
    V = []
    for f in sorted(glob.glob(f"{INPUT}/**/takes.bin", recursive=True)):
        with tarfile.open(f) as t: t.extractall(f"{W}/t", filter="data")
    V = sorted(glob.glob(f"{W}/t/takes/*.mp4")); random.Random(0).shuffle(V); D = []
    for f in V[:500]:
        cap = cv2.VideoCapture(f); cap.set(1, 20); ok, x = cap.read()
        if not ok: continue
        x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB); p, r = blaze(x), lm.detect(M.Image(image_format=M.ImageFormat.SRGB, data=x))
        if p is None or not r.face_landmarks: continue
        q = np.array([(r.face_landmarks[0][j].x * x.shape[1], r.face_landmarks[0][j].y * x.shape[0]) for j in (5, 411, 199, 187)]); a, b = q.min(0), q.max(0); D.append((*p, *(a + b) / 2, (b - a).max() / 2))
    D = np.array(D); x, y, s, mx, my, cx, cy, h = D.T; a = np.median(h / s); b = np.polyfit((x - mx) / s, (cx - mx) / s, 1); c = np.linalg.lstsq(np.stack([np.ones(len(D)), (y - my) / s], 1), (cy - my) / s, rcond=None)[0]
    say("口元の枠", len(D), "枚", f"a={a:.3f} b={b} c={c} ずれ（枠の半分に対する%）: 大きさ {100 * np.median(np.abs(a * s - h) / h):.0f} 横 {100 * np.median(np.abs(mx + b[0] * (x - mx) - cx) / h):.0f} 縦 {100 * np.median(np.abs(my + c[0] * s + c[1] * (y - my) - cy) / h):.0f}"); return [round(float(v), 4) for v in (a, b[0], c[0], c[1])]

def main():
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    os.makedirs(W, exist_ok=True); frame = fit_frame(); R = "enactic/avista-large"; p = AutoProcessor.from_pretrained(R, trust_remote_code=True); m = AutoModelForSpeechSeq2Seq.from_pretrained(R, trust_remote_code=True).float(); tk = p.tokenizer; bos, eos = (tk.convert_tokens_to_ids(x) for x in ("<s>", "</s>")); say({k: v for k, v in m.config.to_dict().items() if k in ("encoder_layers", "encoder_embed_dim", "encoder_attention_heads", "decoder_layers", "decoder_embed_dim", "decoder_attention_heads", "do_stable_layer_norm", "modality_fuse", "vocab_size", "decoder_learned_pos", "share_decoder_input_output_embed", "max_target_positions")})
    f = max(glob.glob(f"{INPUT}/**/big.pt", recursive=True), key=os.path.getmtime); m.load_state_dict({a: q.float() for a, q in torch.load(f, weights_only=True).items()}); m.eval(); bad = [n for n, q in m.state_dict().items() if q.is_floating_point() and not torch.isfinite(q).all()]; say(f, "壊れた重み", bad[:5]); assert not bad
    D = [c for f in glob.glob(f"{INPUT}/**/mouth.pt", recursive=True) for c in torch.load(f, weights_only=False)]; G = {}
    for k in ("talk", "press"):
        C = []
        for c in D:
            if c["kind"] != k or not (c.get("held") or (k == "talk" and HOLD.search(c["who"]))): continue
            ch, i = c["chars"], 0
            while i < len(ch):
                j = min(len(ch), i + 20)
                while i + 8 < j < len(ch) and not ch[j][3]: j -= 1
                a, b = max(0, int(ch[i][1] * 25) - 3), min(len(c["video"]), math.ceil(ch[j-1][2] * 25) + 3)
                if j - i >= 4 and b - a >= 10: C.append((c["video"][a:b].clone(), "".join(x[0] for x in ch[i:j])))
                i = j
        random.Random(0).shuffle(C); G[k] = C[:60]
    del D; clean = lambda q: re.sub(r"[、。,.!?！？「」\s]+", "", tk.decode(q, skip_special_tokens=True)); old = {}
    with torch.no_grad():
        for k, C in G.items():
            r = []
            for v, t in C:
                x = ((v.float() / 255 - .421) / .165)[None, :, None]; M = torch.zeros(1, len(v), dtype=torch.bool); e = m.avhubert(pixel_values=x, padding_mask=M); o = m.generate(input_values=torch.zeros(1, len(v), 104), padding_mask=M, encoder_outputs=e, num_beams=1, do_sample=False, max_new_tokens=40); r.append(clean(o[0]))
            old[k] = r
    say("元のモデルで読んだ"); shape, feat = export(m, bos, B); del m; read, took = reader(B, bos, eos, shape)
    for k, C in G.items():
        r = [clean(read(v)) for v, _ in C]; n = sum(len(t) for _, t in C); say(f"{'普段の話' if k == 'talk' else '会見など'} {len(C)}文: 元のモデル {100 * sum(min(cer(t, a), 9 * len(t)) for (_, t), a in zip(C, old[k])) / n:.1f}% / ブラウザ用 {100 * sum(min(cer(t, a), 9 * len(t)) for (_, t), a in zip(C, r)) / n:.1f}% / 同じ答え {sum(a == b for a, b in zip(old[k], r))}")
        for (_, t), a, b in list(zip(C, old[k], r))[:5]: print("  ", t, "|", a, "|", b, flush=True)
    n = sum(len(v) for C in G.values() for v, _ in C); say("かかった時間（映像1秒あたり）", {k: f"{v / (n / 25):.2f}秒" for k, v in took.items()}); pack(B, tk, bos, eos, shape, feat, frame); say("全部おわり")

if __name__ == "__main__": main()
