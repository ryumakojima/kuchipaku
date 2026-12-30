"""日本語専用の公開モデル（AVista = Japanese AV-HuBERT）に、音なしの映像だけを見せて、いまのモデルと同じ文で比べる（CPUだけ、学習なし）"""
import glob, json, os, subprocess, sys, tarfile, time, traceback
FILES = __FILES__
W = os.environ.setdefault("KUCHI", "/tmp/kuchi"); INPUT = os.environ.get("INPUT", "/kaggle/input"); OUT = os.environ.get("OUT", "/kaggle/working"); os.environ.setdefault("MULTIVSR", f"{W}/multivsr"); T0 = time.time()
os.makedirs(f"{W}/ckpt", exist_ok=True); sh = lambda c: subprocess.run(c, shell=True, check=True); say = lambda *a: print(f"[{(time.time() - T0) / 60:.0f}分]", *a, flush=True)
for n, c in FILES.items(): open(f"{W}/{n}", "w", encoding="utf-8").write(c)
BASE, TK, CR = f"{W}/data", f"{W}/takes", f"{W}/crops"

def frames(file, a, b):
    import cv2, numpy as np
    cap = cv2.VideoCapture(f"{CR}/{os.path.splitext(file)[0]}.mp4"); out = []
    for i in range(b):
        if i < a: cap.grab(); continue
        ok, f = cap.read()
        if not ok: break
        out.append(f[:, :, ::-1])
    cap.release(); return np.stack(out) if out else np.zeros((1, 160, 160, 3), np.uint8)

def groups():
    """ふだんの確認と同じ人・同じ切り方の文"""
    import torch, kuchipaku as k, longlib as L
    src = json.load(open(f"{W}/src_v.json", encoding="utf-8")); N = {}; [N.update(json.load(open(f))) for f in glob.glob(f"{W}/crop[0-9]*.json")]; cache = torch.load(f"{BASE}/cache/clips.pt", weights_only=False); k.FRAMING = cache["framing"]
    who = k.load_others(f"{BASE}/collect/clips.csv"); yt = []
    for a, cs in cache["clips"].items():
        if a[0] in N and len(cs) == 1 and abs(len(cs[0]["feats"][0]) - N[a[0]]) <= 2: yt.append({"feats": [torch.arange(min(N[a[0]], len(cs[0]["feats"][0])))], "text": cs[0]["text"], "chars": cs[0].get("chars"), "src": who.get(a[0], a[0]), "file": a[0]})
    P = [{**L.sub([torch.arange(N[f])], ch, src[f]), "file": f} for f in src if f in N and os.path.exists(f"{TK}/{f[:-4]}.asr") for ch in L.segments(json.load(open(f"{TK}/{f[:-4]}.asr", encoding="utf-8")))]
    text = {}
    for f in glob.glob(f"{INPUT}/**/long.pt", recursive=True):
        for c in torch.load(f, weights_only=False): text.setdefault(c["src"], []).append(c["text"])
    text = {a: "|".join(b) for a, b in text.items()}; _, G = k.groups_of(yt + P)
    return {g: [p for p in ps if p["src"].startswith("http") or p["text"] in text.get(p["src"], p["text"])][:115 if i == 0 else 60] for i, (g, ps) in enumerate(G.items())}

def main():
    sh(f"{sys.executable} -m pip install -q openai-whisper einops linear-attention-transformer==0.19.1 'transformers>=4.50,<5' mediapipe python_speech_features sentencepiece"); sh(f"[ -d {W}/multivsr ] || git clone -q --depth 1 https://github.com/Sindhu-Hegde/multivsr {W}/multivsr")
    S = [f for f in glob.glob(f"{INPUT}/**/kuchipaku_state.bin", recursive=True) if "kuchipaku-n" not in f]
    with tarfile.open(max(S, key=os.path.getmtime)) as t: t.extractall(W, filter="data")
    for f in glob.glob(f"{INPUT}/**/crops.bin", recursive=True):
        with tarfile.open(f) as t: t.extractall(W, filter="data")
    sys.path.insert(0, W); import cv2, numpy as np, torch, kuchipaku as k
    G = groups(); fr = {g: [frames(p["file"], int(p["feats"][0][0]), int(p["feats"][0][-1]) + 1) for p in ps] for g, ps in G.items()}; say({g: len(x) for g, x in G.items()})
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    proc = AutoProcessor.from_pretrained("enactic/avista-base", trust_remote_code=True); X = {}
    for g in G:
        X[g] = []
        for i, f in enumerate(fr[g]):
            big = np.stack([cv2.resize(x, (320, 320), interpolation=cv2.INTER_CUBIC) for x in f]); X[g].append(proc(raw_audio=None, raw_video=big, extract_mouth=True))
            if i == 0: say("入力の形", {a: tuple(v.shape) for a, v in X[g][0].items() if hasattr(v, "shape")})
        dark = np.mean([float((x["pixel_values"].flatten(2).std(-1) < 1e-3).float().mean()) for x in X[g]]); say(g, f"口が見つからなかったコマ {100 * dark:.1f}%")
    R = {g: [{"正解": p["text"]} for p in ps] for g, ps in G.items()}
    def show(name):
        say("== " + name, {g: f"{100 * sum(min(len(r['正解']) * 9, k.cer(r['正解'], r[name])) for r in rs) / sum(len(r['正解']) for r in rs):.1f}%" for g, rs in R.items()}, "ぴったり", {g: f"{100 * sum(r['正解'] == r[name] for r in rs) / len(rs):.0f}%" for g, rs in R.items()})
    for repo in ("enactic/avista-base", "enactic/avista-large", "enactic/avista-large-plus-v2"):
        try:
            tk = AutoProcessor.from_pretrained(repo, trust_remote_code=True); m = AutoModelForSpeechSeq2Seq.from_pretrained(repo, trust_remote_code=True).eval(); say(repo, f"{sum(p.numel() for p in m.parameters()) / 1e6:.0f}M")
            for how in ("無音として", "音なしとして"):
                name = f"{repo.split('/')[1]} {how}"; bad = None
                for g in G:
                    for x, r in zip(X[g], R[g]):
                        z = dict(x)
                        if how == "音なしとして": z["input_values"] = None
                        try:
                            with torch.no_grad(): r[name] = k.clean(tk.decode(m.generate(**z, num_beams=5, max_new_tokens=60)[0], skip_special_tokens=True))
                        except Exception as e: bad = e; break
                    if bad: break
                if bad: say(name, "だめ:", repr(bad)[:300]); [r.pop(name, None) for rs in R.values() for r in rs]
                else: show(name)
            del m
        except Exception: say(repo, "だめ", traceback.format_exc()[-900:])
    sh(f"[ -f {W}/ckpt/visual.pth ] || wget -q -O {W}/ckpt/visual.pth https://www.robots.ox.ac.uk/~vgg/research/vtp-for-lip-reading/checkpoints/extended_train_data/feature_extractor.pth")
    vis, m = k.load_visual(f"{BASE}/visual.pth" if os.path.exists(f"{BASE}/visual.pth") else f"{W}/ckpt/visual.pth"), k.load_reader(f"{BASE}/model.pt"); vis.eval()
    for g in G:
        for f, r in zip(fr[g], R[g]): r["いま"] = (k.read(m, k.features(vis, f), n=1) or [""])[0]
    show("いま")
    for g, rs in R.items():
        for r in rs[:14]: print(g, json.dumps(r, ensure_ascii=False), flush=True)
    json.dump(R, open(f"{OUT}/jp.json", "w"), ensure_ascii=False); say("全部おわり")

if __name__ == "__main__": main()
