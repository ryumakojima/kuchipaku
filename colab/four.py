"""Colabで、自分で用意した動画（/tmp/kuchi/yt4）を学習に足す。start.py から JOB = {"GO": "four.py", "KEEP": "1"} で動く
切り出し → 文字起こし → 口の特徴 → 自分の口（/tmp/kuchi/mine）で今のモデルを測る → Kaggleの大きい学習（n）を待つ → それに足して学習 → 良くなれば Kaggle の kuchipaku-colab へ → 自分用の学習"""
import csv, glob, json, math, multiprocessing as mp, os, re, shutil, subprocess, sys, tarfile, time
W = "/tmp/kuchi"; R = f"{W}/repo/colab"; ME = "ryumakojima"; OUT = f"{W}/out"; HOME = "/content/drive/MyDrive/口パク作業"
os.environ.update(KUCHI=W, OUT=OUT, INPUT=f"{W}/inp", MULTIVSR=f"{W}/multivsr", LONG=W, FR="1800")
sh = lambda c: subprocess.run(c, shell=True, check=True); rd = lambda n: open(f"{R}/{n}", encoding="utf-8").read(); T0 = time.time(); say = lambda *a: print(f"[{(time.time() - T0) / 60:.0f}分]", *a, flush=True)

def cut_all(T):
    """yt4 の動画から、1人が正面で話している場面を切り出す"""
    import requests
    for d in (T.TK, f"{W}/inp4"): os.makedirs(d, exist_ok=True)
    open(f"{W}/yunet.onnx", "wb").write(requests.get(T.YUNET, timeout=60).content); T.PER = 45 * 60; F = sorted(glob.glob(f"{W}/yt4/*")); rows = []
    with mp.Pool(len(F)) as p:
        for name, r, note in p.imap_unordered(T.process, [(f, f"drive{i}") for i, f in enumerate(F)]): rows += r; say(name, os.path.basename(F[int(name[5:])])[:30], note)
    csv.writer(open(f"{W}/takes4.csv", "w", newline="", encoding="utf-8")).writerows([["file", "source", "start_sec", "sec", "face", "side"]] + rows)

def own_clips(k, vis):
    """mine.py が区切った自分の文"""
    import numpy as np
    S = [k.clean(l) for l in open(f"{R}/script.txt", encoding="utf-8") if l.strip()]; out = []
    for d in sorted(glob.glob(f"{W}/mine_*")):
        if not os.path.exists(f"{d}/own.json"): continue
        g = json.load(open(f"{d}/seg.json")); o = json.load(open(f"{d}/own.json")); F = np.load(f"{d}/faces.npy"); P = []
        for (a, b), j in zip(g["audio" if g["voice"] else "mouth"], o):
            if P and P[-1][2] == j: P[-1] = [P[-1][0] if a - P[-1][1] < 32 else a, b, j]
            else: P.append([a, b, j])
        out += [{"feats": [k.features(vis, F[max(0, a - 4):b + 5]).half()], "text": S[j], "src": "声あり" if g["voice"] else "口パク"} for a, b, j in P]
    return out

def main():
    sh(f"mkdir -p {W}/ckpt {OUT} {W}/inp/state && rm -rf {W}/takes {W}/feat*.pt"); sh(f"{sys.executable} -m pip install -q kaggle==2.2.6 openai-whisper einops linear-attention-transformer==0.19.1 uv")
    sh(f"[ -d {W}/multivsr ] || git clone -q --depth 1 https://github.com/Sindhu-Hegde/multivsr {W}/multivsr"); sh(f"cp {R}/*.py {R}/script.txt {W}/")
    for u, f in (("vtp-for-lip-reading/checkpoints/extended_train_data/feature_extractor.pth", "visual"), ("multivsr/model.pth", "reader")): sh(f"[ -f {W}/ckpt/{f}.pth ] || (wget -q -O {W}/x.part https://www.robots.ox.ac.uk/~vgg/research/{u} && mv {W}/x.part {W}/ckpt/{f}.pth)")
    sh(f"cd {W}/inp/state && kaggle datasets download {ME}/kuchipaku-colab -f kuchipaku_state.bin -p . > /dev/null && if [ -f kuchipaku_state.bin.zip ]; then unzip -qo kuchipaku_state.bin.zip && rm kuchipaku_state.bin.zip; fi")
    with tarfile.open(f"{W}/inp/state/kuchipaku_state.bin") as t: t.extractall(W, filter="data")
    shutil.copy(f"{W}/data/model.pt", f"{W}/live.pt"); say("準備OK / CPU", os.cpu_count())
    open(f"{W}/takeslib.py", "w", encoding="utf-8").write(rd("takes.py").replace("__FILES__", "{}", 1).replace("__PARTS__", "1", 1).replace("__PART__", "0", 1)); open(f"{W}/longlib.py", "w", encoding="utf-8").write(rd("long.py").replace("__FILES__", "{}", 1)); sys.path.insert(0, W)
    import takeslib as T; cut_all(T)
    import torch, kuchipaku as k, longlib as L
    for f in sorted(glob.glob(f"{W}/mine/*.MOV")):                      # 自分の口で、いまページにあるモデルを測る
        if "(" in f: continue
        n = os.path.basename(f)[:-4]; r = subprocess.run([sys.executable, f"{W}/mine.py", f, f"{W}/mine_{n}", f"{W}/live.pt", f"{W}/script.txt"], capture_output=True, text=True); print(r.stdout[-2500:], r.stderr[-800:] if r.returncode else "", flush=True)
    V = f"{W}/kvenv"; sh(f"{sys.executable} -m uv venv -q --clear --python 3.12 {V} && {sys.executable} -m uv pip install -q --python {V}/bin/python faster-whisper==1.2.1 'av<17' nvidia-cublas-cu12 'nvidia-cudnn-cu12==9.*'")
    nv = f"{V}/lib/python3.12/site-packages/nvidia"; env = {**os.environ, "LD_LIBRARY_PATH": f"{nv}/cublas/lib:{nv}/cudnn/lib:" + os.environ.get("LD_LIBRARY_PATH", "")}; env.pop("PYTHONPATH", None)
    sh(f"env -u PYTHONPATH {V}/bin/python -c \"from faster_whisper import WhisperModel as M; M('large-v3-turbo', device='cpu', compute_type='int8')\"")
    cache = torch.load(f"{L.BASE}/cache/clips.pt", weights_only=False); k.FRAMING = cache["framing"]
    L.pair(L.ASR, "asr", f"{V}/bin/python", env, L.TK, each=2); say("文字起こしが終わりました"); L.pair(L.FEAT, "feat", sys.executable, dict(os.environ), L.TK, cache["framing"], each=3); say("口の特徴が終わりました"); finish(k, L)

def finish(k, L):
    import torch
    F = {}; mins = lambda cs: sum(len(c["feats"][0]) for c in cs) / 25 / 60
    for f in glob.glob(f"{W}/feat*.pt"): F.update(torch.load(f, weights_only=False))
    Q = {r["file"]: r for r in csv.DictReader(open(f"{W}/takes4.csv", encoding="utf-8"))}
    new = [{**L.sub(x, ch, f"{Q[f]['source']}#{int(float(Q[f]['start_sec']) // 300)}"), "face": int(Q[f]["face"])} for f, x in F.items() if os.path.exists(f"{L.TK}/{f[:-4]}.asr") for ch in L.segments(json.load(open(f"{L.TK}/{f[:-4]}.asr", encoding="utf-8")))]      # 5分ごとに別の動画として数える
    live = k.load_reader(f"{W}/live.pt"); say(f"もらった動画: 使えそうな文 {len(new)}個 {mins(new):.0f}分"); new = [c for c in L.matched(live, new) if c["gain"] >= .5]; say(f"もらった動画: 口と合っている {len(new)}個 {mins(new):.0f}分", {s: round(mins([c for c in new if c["src"].startswith(s)]), 1) for s in sorted({c["src"].split("#")[0] for c in new})}); torch.save(new, f"{W}/new4.pt")
    vis = k.load_visual(f"{W}/ckpt/visual.pth"); own = own_clips(k, vis); say(f"自分の文 {len(own)}個 / いまページのモデル: 誤り率 {k.score(live, own):.1f}%" if own else "自分の文なし")
    while True:                                                         # Kaggleの大きい学習を待つ
        c = subprocess.run(["kaggle", "kernels", "status", f"{ME}/kuchipaku-n"], capture_output=True, text=True).stdout.upper()
        if "RUNNING" not in c and "QUEUED" not in c and c.strip(): break
        time.sleep(180)
    say("大きい学習:", c.strip()[-60:]); assert "COMPLETE" in c, "大きい学習が失敗しています"
    sh(f"rm -rf {W}/n && mkdir -p {W}/n && kaggle kernels output {ME}/kuchipaku-n -p {W}/n > /dev/null"); print(open(f"{W}/n/result.txt", encoding="utf-8").read()[:400], flush=True)
    shutil.rmtree(f"{W}/data")
    with tarfile.open(f"{W}/n/kuchipaku_state.bin") as t: t.extractall(W, filter="data")
    big = k.load_reader(f"{W}/data/model.pt"); press = torch.load(f"{W}/n/long.pt", weights_only=False)
    yt = [c for c in k.prepare(f"{L.BASE}/videos", f"{L.BASE}/cache", vis, big, others=k.load_others(f"{L.BASE}/collect/clips.csv")) if c["src"].startswith("http")]; del vis
    tr, G = k.groups_of(yt + press); base = f"{W}/ckpt/reader.pth"; m = k.load_reader(base); k.FR, k.MOST = int(os.environ["FR"]), 24
    b = {g: k.score(m, x) for g, x in G.items()}; old = {g: round(k.score(live, x), 1) for g, x in G.items()}; say("いまページ", L.losses(live, G), old, "/ 大きい学習", L.losses(big, G), {g: round(k.score(big, x), 1) for g, x in G.items()}, f"/ 自分の口 {k.score(big, own):.1f}%" if own else "")
    n0 = L.total(L.losses(big, G)); A = {"n": {a: p.detach().half().cpu().clone() for a, p in big.named_parameters()}}; del live, big; torch.cuda.empty_cache()
    Y = [c for c in tr if c["src"].startswith("http")]; P = [c for c in tr if not c["src"].startswith("http") and c.get("gain", 9) >= .5]; say(f"学習: YouTube {mins(Y):.0f}分 / もらった動画 {mins(new):.0f}分 / 会見など {mins(P):.0f}分")
    A["y"] = L.fit(base, Y * 2 + new, G, 8, lr=2e-5, ema=.995, name="YouTubeともらった動画"); A["f"] = L.fit(f"{W}/data/model.pt", Y * 3 + new + P, G, 30, lr=2e-5, cap=90, name="大きい学習の続き")
    D = dict(m.named_parameters()); best = (9e9, None, None)
    def put(w):
        with torch.no_grad(): [D[a].copy_(sum(A[x][a].float() * q for x, q in w.items())) for a in A["y"]]
    for w in [{"n": 1}, {"f": 1}] + [{x: 1 - q, "y": q} for x in ("n", "f") for q in (.15, .3, .45, .6)] + [{"n": (1 - q) / 2, "f": (1 - q) / 2, "y": q} for q in (0, .15, .3, .45)]:
        put(w); v = L.losses(m, G); say("混ぜる", w, v)
        if L.total(v) < best[0]: best = (L.total(v), w, v)
    put(best[1]); a = {g: k.score(m, x) for g, x in G.items()}; say("一番よい混ぜ方", best, a, f"/ 自分の口 {k.score(m, own):.1f}%" if own else "")
    t = "文字誤り率  " + "、".join(f"{g}: {b[g]:.1f}% → {a[g]:.1f}%（いまのモデル {old[g]:.1f}%）" for g in G) + f"\n混ぜ方: {best[1]}\n"
    for c in [c for g in G.values() for c in g[:8]]: t += f"\n正解: {c['text']}\n読み: {(k.read(m, c['feats'][0], n=1) or ['(なし)'])[0]}\n"
    open(f"{L.BASE}/model.pt.txt", "w", encoding="utf-8").write(t); torch.save({"state_dict": {n: p.detach().half().cpu() if p.is_floating_point() else p.cpu() for n, p in m.state_dict().items()}, "framing": k.FRAMING}, f"{L.BASE}/model.pt"); del m, D; torch.cuda.empty_cache()
    if best[0] < n0 - .001:                                             # 大きい学習だけより良くなったときだけ、ページ用に渡す
        json.dump({"at": int(time.time()), "target": 60, "minutes": round(mins(press) + mins(yt) + mins(new), 1), "clips": len(press) + len(yt) + len(new), "finished": True, "mode": "学習だけ", "blocked": False, "before": list(b.values())[0], "after": list(a.values())[0], "groups": {g: [b[g], a[g]] for g in b}, "old": old, "mix": best[1]}, open(f"{OUT}/summary.json", "w"))
        shutil.copy(f"{L.BASE}/model.pt.txt", f"{OUT}/result.txt"); shutil.copy(f"{L.BASE}/collect/credits.csv", OUT); json.dump({"title": "kuchipaku-colab", "id": f"{ME}/kuchipaku-colab", "licenses": [{"name": "other"}]}, open(f"{OUT}/dataset-metadata.json", "w"))
        with tarfile.open(f"{OUT}/kuchipaku_state.bin", "w") as t: t.add(L.BASE, "data")
        for _ in range(4):
            c = subprocess.run(["kaggle", "datasets", "version", "-p", OUT, "-m", "four"], capture_output=True, text=True)
            if c.returncode == 0: say("Kaggleに戻しました"); break
            print(c.stdout[-300:], c.stderr[-300:], flush=True); time.sleep(60)
    else: say("大きい学習だけのほうがよいので、そのまま使います")
    if own:                                                             # 自分の口に合わせた学習（結果はDriveの中だけ）
        r = subprocess.run([sys.executable, f"{W}/own_train.py", HOME], capture_output=True, text=True); print(r.stdout[-6000:], r.stderr[-1500:] if r.returncode else "", flush=True); open(f"{HOME}/自分_学習.txt", "w", encoding="utf-8").write(r.stdout + (r.stderr[-3000:] if r.returncode else ""))
    say("全部おわり")

if __name__ == "__main__":
    if sys.argv[1:] == ["finish"]:
        sys.path.insert(0, W); import kuchipaku as k, longlib as L; import torch; k.FRAMING = torch.load(f"{L.BASE}/cache/clips.pt", weights_only=False)["framing"]; finish(k, L)
    else: main()
