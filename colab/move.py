"""合成データの最後の試し（KaggleのGPU、1時間弱）: 本物の人の「話す動き」だけを、AIが作った実在しない大人の顔に移す（LivePortrait、MITライセンス。顔さがしは InsightFace を使わず mediapipe）
同じ100個の場面で、読唇モデルが「口と文が合っている」と感じる割合を本物とくらべる。75%に届かなければ、合成データはここで終わり。移し方は2通り
  そのまま = 表情の動きを本物と同じ値にする / 差だけ = その人の平均からの動きだけを足す"""
import glob, json, multiprocessing as mp, os, random, re, subprocess, sys, tarfile, time
FILES = __FILES__; W = os.environ.get("WORK", "/tmp/move"); INPUT = os.environ.get("INPUT", "/kaggle/input"); OUT = os.environ.get("OUT", "/kaggle/working"); R = "/tmp/repo"; LP = f"{W}/LivePortrait"; T0 = time.time(); say = lambda *a: print(f"[{(time.time() - T0) / 60:.0f}分]", *a, flush=True)
IDX = (5, 411, 199, 187); SHAPE = [127, 234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454, 356, 70, 63, 105, 66, 107, 336, 296, 334, 293, 300, 33, 133, 362, 263, 1, 61, 291, 0, 17]      # 眉からあごまで

def marks(x):
    """顔の目印（478点、画面の大きさで）。見つからなければ None"""
    import mediapipe as M, numpy as np
    global DET
    if "DET" not in globals():
        O = M.tasks.vision; DET = O.FaceLandmarker.create_from_options(O.FaceLandmarkerOptions(base_options=M.tasks.BaseOptions(model_asset_path=f"{W}/face.task"), running_mode=O.RunningMode.IMAGE, num_faces=1))
    r = DET.detect(M.Image(image_format=M.ImageFormat.SRGB, data=x)); return np.array([(q.x * x.shape[1], q.y * x.shape[0]) for q in r.face_landmarks[0]], np.float32) if r.face_landmarks else None

def square(x, p, scale, up, turn=True, n=256):
    """LivePortrait と同じ切り方（目と口を結ぶ線をまっすぐにして、顔の scale 倍の正方形）"""
    import cv2, numpy as np
    q = p[SHAPE]; eye, lip = p[[33, 133, 362, 263]].mean(0), p[[61, 291]].mean(0); uy = (lip - eye) / max(1e-3, np.linalg.norm(lip - eye)) if turn else np.array([0., 1.]); ux = np.array([uy[1], -uy[0]]); c = q.mean(0); z = (q - c) @ np.array([ux, uy]).T; a, b = z.min(0), z.max(0); s = (b - a).max() * scale; mid = c + ux * (a + b)[0] / 2 + uy * (a + b)[1] / 2 + uy * up * s; k = n / s
    A = np.array([[ux[0] * k, ux[1] * k, 0], [uy[0] * k, uy[1] * k, 0]], np.float64); A[:, 2] = n / 2 - A[:, :2] @ mid; return cv2.warpAffine(x, A, (n, n), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

def drive(job):
    """本物の場面 → 動きを読み取るための 256×256 のコマと、口の開き"""
    import cv2, numpy as np
    n, f, a, T = job; cap = cv2.VideoCapture(f); X = []
    for i in range(a + T):
        ok, x = cap.read()
        if not ok: break
        if i >= a: X.append(cv2.cvtColor(x, cv2.COLOR_BGR2RGB))
    P = [marks(x) for x in X]; good = [p for p in P if p is not None]
    if len(X) < 10 or len(good) < .9 * len(X): return n, None, None
    return n, np.stack([square(x, np.mean(good, 0), 2.2, -.1, False) for x in X]), np.array([gap(p) for p in P])

def gap(p):
    import numpy as np
    return float(np.linalg.norm(p[13] - p[14]) / max(1, np.linalg.norm(p[78] - p[308]))) if p is not None else float("nan")

def source(job):
    import cv2, numpy as np
    n, jpg = job; x = cv2.imdecode(np.frombuffer(jpg, np.uint8), 1)[:, :, ::-1].copy(); p = marks(x); return n, None if p is None else square(x, p, 2.3, -.125)

def mouth(job):
    """作った顔 → 口元の 88×88（colab/mouth.py と同じ切り方）と、口の開き"""
    import cv2, numpy as np
    n, X = job; out, last, miss, G = [], None, 0, []
    for x in X:
        x = cv2.resize(x, (256, 256), interpolation=cv2.INTER_AREA); p = marks(x); G.append(gap(p))
        if p is not None: q = p[list(IDX)]; a, b = q.min(0), q.max(0); last = int((a[0] + b[0]) / 2), int((a[1] + b[1]) / 2), max(8, int((b - a).max() / 2))
        else: miss += 1
        if last is None: out.append(np.zeros((88, 88), np.uint8)); continue
        cx, cy, s = last; z = x[max(0, cy - s):cy + s, max(0, cx - s):cx + s]; out.append(cv2.cvtColor(cv2.resize(z, (88, 88)), cv2.COLOR_RGB2GRAY) if z.size else np.zeros((88, 88), np.uint8))
    return n, np.stack(out) if miss < .1 * len(X) else None, np.array(G)

class Mover:
    def __init__(s, dev):
        import torch, yaml
        sys.path.insert(0, LP)
        from src.utils.helper import load_model
        from src.utils.camera import headpose_pred_to_degree as deg, get_rotation_matrix as rot
        s.t, s.dev, s.deg, s.rot = torch, dev, deg, rot; C = yaml.safe_load(open(f"{LP}/src/config/models.yaml")); B = f"{W}/lpw/liveportrait"; g = lambda f, k: load_model(f"{B}/{f}.pth", C, dev, k)
        s.F, s.M, s.Wp, s.G, s.S = g("base_models/appearance_feature_extractor", "appearance_feature_extractor"), g("base_models/motion_extractor", "motion_extractor"), g("base_models/warping_module", "warping_module"), g("base_models/spade_generator", "spade_generator"), g("retargeting_models/stitching_retargeting_module", "stitching_retargeting_module")["stitching"]
    def ten(s, x): return s.t.from_numpy(x).permute(0, 3, 1, 2).to(s.dev).float() / 255
    def amp(s): return s.t.autocast(s.dev, dtype=s.t.float16, enabled=s.dev == "cuda")
    def info(s, x):
        with s.amp(): k = s.M(x)
        k = {a: b.float() for a, b in k.items()}; n = len(x); return {"R": s.rot(s.deg(k["pitch"])[:, None], s.deg(k["yaw"])[:, None], s.deg(k["roll"])[:, None]), "exp": k["exp"].reshape(n, -1, 3), "kp": k["kp"].reshape(n, -1, 3), "scale": k["scale"].reshape(n, 1, 1), "t": k["t"].reshape(n, 1, 3)}
    def run(s, face, frames, way, size=16):
        """face: 256×256×3、frames: コマ数×256×256×3 → コマ数×512×512×3"""
        import numpy as np
        with s.t.no_grad():
            x = s.ten(face[None]); S = s.info(x)
            with s.amp(): f = s.F(x)
            f = f.float(); D = [s.info(s.ten(frames[i:i + 32])) for i in range(0, len(frames), 32)]; D = {k: s.t.cat([d[k] for d in D]) for k in D[0]}; T = len(frames); flat = s.t.tensor([1., 1., 0.], device=s.dev)
            ref = s.t.linalg.svd(D["R"].mean(0)); R0 = ref[0] @ ref[2]; R = (D["R"] @ R0.T) @ S["R"]                     # 顔の向きは、その人の平均からの動きだけ
            e = D["exp"] if way == "そのまま" else S["exp"] + D["exp"] - D["exp"].mean(0, keepdim=True); t = S["t"] + (D["t"] - D["t"].mean(0, keepdim=True)); sc = S["scale"] * D["scale"] / D["scale"].mean()
            a = S["scale"] * (S["kp"] @ S["R"] + S["exp"]) + S["t"] * flat; b = sc * (S["kp"] @ R + e) + t * flat; n = a.shape[1]; d = s.S(s.t.cat([a.expand(T, -1, -1).reshape(T, -1), b.reshape(T, -1)], 1)); b = b + d[:, :3 * n].reshape(T, n, 3); b[:, :, :2] += d[:, 3 * n:3 * n + 2].reshape(T, 1, 2); out = []
            for i in range(0, T, size):
                q = b[i:i + size]; m = len(q)
                with s.amp(): y = s.G(feature=s.Wp(f.expand(m, -1, -1, -1, -1), kp_source=a.expand(m, -1, -1), kp_driving=q)["out"])
                out.append((y.float().clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy())
        return np.concatenate(out)

def setup():
    sh = lambda c: subprocess.run(c, shell=True, check=True); sh(f"{sys.executable} -m pip install -q 'transformers==4.53.3' einops mediapipe python_speech_features librosa deepspeed sentencepiece pykakasi pyyaml rich timm")
    sh(f"git clone -q --depth 1 https://github.com/KwaiVGI/LivePortrait {LP}; git clone -q --depth 1 https://github.com/ryumakojima/kuchipaku {R}"); sh(f"wget -q -O {W}/face.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task")
    from huggingface_hub import hf_hub_download as get
    for f in ("base_models/appearance_feature_extractor", "base_models/motion_extractor", "base_models/warping_module", "base_models/spade_generator", "retargeting_models/stitching_retargeting_module"): get("KlingTeam/LivePortrait", f"liveportrait/{f}.pth", local_dir=f"{W}/lpw")

def main():
    import numpy as np
    os.makedirs(W, exist_ok=True); setup(); import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"; one = lambda n: torch.load(glob.glob(f"{INPUT}/**/{n}.pt", recursive=True)[0], weights_only=False); real, faces = one("real"), one("faces"); at = {}
    for f in glob.glob(f"{INPUT}/**/takes.bin", recursive=True):
        d = f"{W}/{'two' if 'more' in f else 'one'}"; os.makedirs(d, exist_ok=True)
        with tarfile.open(f) as t: t.extractall(d, filter="data")
    for f in glob.glob(f"{INPUT}/**/talk.pt", recursive=True):
        for c in torch.load(f, weights_only=False): at[(c["src"], "".join(x[0] for x in c["chars"]))] = (f"{W}/{'two' if 'choose2' in f else 'one'}/takes/{c['file']}", c["from"])
    J = [(n, *at[(c["src"], c["text"])], len(c["video"])) for n, c in enumerate(real) if (c["src"], c["text"]) in at]; rnd = random.Random(3); say("本物", len(real), "→ もとの映像が見つかった", len(J), dev); A = {}; pick = rnd.sample(range(len(faces)), 200)
    with mp.get_context("spawn").Pool(os.cpu_count()) as pool:
        V = {n: (x, g) for n, x, g in pool.imap_unordered(drive, [j for j in J if os.path.exists(j[1])]) if x is not None}; S = [x for _, x in pool.imap(source, [(i, faces[i]["jpg"]) for i in pick]) if x is not None]; say("動きの見本", len(V), "/ 顔", len(S)); mv = Mover(dev); t1 = time.time(); k = 0
        for way in ("そのまま", "差だけ"):
            wait = []; A[way] = {}; r = []
            for i, (n, (x, g)) in enumerate(V.items()):
                y = mv.run(S[i % len(S)], x, way); k += len(y); wait.append((n, g, pool.apply_async(mouth, ((n, y),))))
                if i in (2, 50): say(" ", way, i + 1, "個", f"{k / (time.time() - t1):.0f}コマ/秒")
                if i % 25 == 0 and way == "そのまま":
                    import cv2; cv2.imwrite(f"{OUT}/look{i}.jpg", np.hstack([S[i % len(S)], *[cv2.resize(q, (256, 256)) for q in y[::max(1, len(y) // 4)][:4]]])[:, :, ::-1])
                while len(wait) > 8: break_ = wait.pop(0); _, v, h = break_[2].get(); A[way][break_[0]] = v; ok = np.isfinite(h) & np.isfinite(break_[1][:len(h)]); r.append(np.corrcoef(h[ok], break_[1][:len(h)][ok])[0, 1]) if ok.sum() > 10 else None
            for m, g, job in wait: _, v, h = job.get(); A[way][m] = v; ok = np.isfinite(h) & np.isfinite(g[:len(h)]); r.append(np.corrcoef(h[ok], g[:len(h)][ok])[0, 1]) if ok.sum() > 10 else None
            say(way, "できた", sum(v is not None for v in A[way].values()), "/ 口の開きが本物と同じ動きか（1が完全に同じ）", f"{np.nanmedian(r):.2f}")
    del mv; torch.cuda.empty_cache(); src = open(f"{R}/colab/ctc.py", encoding="utf-8").read().replace("__FILES__", repr({"big.py": open(f"{R}/colab/big.py", encoding="utf-8").read()}), 1); open(f"{W}/ctc.py", "w", encoding="utf-8").write(src); ctc = [f for f in glob.glob(f"{INPUT}/**/ctc.pt", recursive=True)][0]; res = {}
    for way, D in A.items():
        d = f"{W}/chk_{len(res)}"; os.makedirs(d, exist_ok=True); torch.save([{**real[n], "video": torch.from_numpy(v), "held": True, "who": "合成"} for n, v in D.items() if v is not None] + [{**c, "held": False, "who": "本物"} for c in real], f"{d}/mouth.pt"); say("==", way, "（下の「普段の話」が合成、「学習した人」が本物）")
        q = subprocess.run([sys.executable, "-u", f"{W}/ctc.py"], capture_output=True, text=True, env={**os.environ, "INPUT": d, "OUT": d, "RESUME": ctc, "ONLY_TEST": "1", "NOSETUP": "1"}); log = q.stdout; print("\n".join(l for l in log.splitlines() if l.startswith(("[", "普段", "学習した人")))[:6000], flush=True)
        if q.returncode: print(q.stderr[-2500:], flush=True)
        m = re.search(r"もとのモデル 普段の話: .*良かった (\d+)%", log); res[way] = int(m[1]) if m else -1
    say("口と文が合っていると感じた割合（本物は82%、合格は75%）", res, "→", "合格" if max(res.values()) >= 75 else "不合格。合成データはここで終わり")

if __name__ == "__main__": main()
