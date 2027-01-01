"""合成データ: 実在しない顔に、本物の日本語の音声に合わせて口を動かさせる（MuseTalk 1.5）。結果は mouth.pt（口元の映像 88×88。形は colab/mouth.py と同じ）
入力: colab/prep.py の faces.pt と sound.pt。MODELS に MuseTalk・VAE・whisper-tiny"""
import glob, json, math, multiprocessing as mp, os, random, sys, time
INPUT = os.environ.get("INPUT", "/content/prep"); OUT = os.environ.get("OUT", "/content/fake"); MODELS = os.environ.get("MODELS", "/content/mt"); MINUTES = float(os.environ.get("MINUTES", 180)); SEED = int(os.environ.get("SEED", 0)); ONLY = os.environ.get("ONLY", ""); TASK = os.environ.get("TASK", "/content/face.task"); BATCH = int(os.environ.get("BATCH", 48))
T0 = time.time(); say = lambda *a: print(f"[{(time.time() - T0) / 60:.0f}分]", *a, flush=True); IDX = (5, 411, 199, 187)

def finish(job):
    """作った顔をもとの写真に戻し、カメラらしい揺れと画質を足して、口元を切り出す（切り出し方は colab/mouth.py と同じ）"""
    import cv2, mediapipe as M, numpy as np
    global DET
    if "DET" not in globals():
        cv2.setNumThreads(1); O = M.tasks.vision; DET = O.FaceLandmarker.create_from_options(O.FaceLandmarkerOptions(base_options=M.tasks.BaseOptions(model_asset_path=TASK), running_mode=O.RunningMode.IMAGE, num_faces=1))
    n, jpg, box, gen, seed = job; r = np.random.RandomState(seed); x0 = cv2.imdecode(np.frombuffer(jpg, np.uint8), 1)[:, :, ::-1].copy(); x1, y1, x2, y2 = box; w, h = x2 - x1, y2 - y1; T = len(gen)
    e = 12; m = np.zeros((h, w), np.float32); m[h // 2 - e:h - 4, e:w - e] = 1; m = cv2.GaussianBlur(m, (0, 0), 6)[..., None]                      # 下半分だけを、なめらかに入れ替える
    wave = lambda a, s: a * np.sin(2 * np.pi * (np.arange(T) / 25 * r.uniform(.1, s) + r.rand())) + a * .4 * np.sin(2 * np.pi * (np.arange(T) / 25 * r.uniform(.5, 1.5) + r.rand()))
    rot, tx, ty, sc = wave(r.uniform(0, 4), .5), wave(r.uniform(0, 8), .5), wave(r.uniform(0, 8), .5), 1 + wave(r.uniform(0, .04), .4); gain, off, gam, blur, noise = r.uniform(.75, 1.2), r.uniform(-20, 20), r.uniform(.8, 1.25), r.uniform(0, 1.6), r.uniform(0, 6); small = r.uniform(.45, 1); H, V = x0.shape[:2]; out, miss, last = [], 0, None
    for t in range(T):
        x = x0.copy(); g = cv2.resize(gen[t], (w, h), interpolation=cv2.INTER_AREA); x[y1:y2, x1:x2] = (g * m + x[y1:y2, x1:x2] * (1 - m)).astype(np.uint8)
        A = cv2.getRotationMatrix2D((V / 2, H / 2), float(rot[t]), float(sc[t])); A[:, 2] += tx[t], ty[t]; x = cv2.warpAffine(x, A, (V, H), borderMode=cv2.BORDER_REFLECT)
        d = DET.detect(M.Image(image_format=M.ImageFormat.SRGB, data=x))
        if d.face_landmarks:
            p = [d.face_landmarks[0][j] for j in IDX]; X, Y = [q.x * V for q in p], [q.y * H for q in p]; s = int(max(max(X) - min(X), max(Y) - min(Y)) / 2); last = int((min(X) + max(X)) / 2), int((min(Y) + max(Y)) / 2), max(8, s)
        else: miss += 1
        if last is None: out.append(np.zeros((88, 88), np.uint8)); continue
        cx, cy, s = last; z = x[max(0, cy - s):cy + s, max(0, cx - s):cx + s]
        if not z.size: out.append(np.zeros((88, 88), np.uint8)); continue
        z = cv2.cvtColor(z, cv2.COLOR_RGB2GRAY).astype(np.float32); z = 255 * np.clip(z / 255, 0, 1) ** gam * gain + off; z = cv2.GaussianBlur(z, (0, 0), blur) if blur > .3 else z; z = cv2.resize(z, None, fx=small, fy=small, interpolation=cv2.INTER_AREA); z = cv2.resize(z, (88, 88)) + r.randn(88, 88) * noise; out.append(np.clip(z, 0, 255).astype(np.uint8))
    look = [np.hstack([x0[:, :, ::-1], cv2.resize(x, (V, H))[:, :, ::-1]])] if seed % 97 == 0 else []
    return n, np.stack(out) if T >= 10 and miss < .1 * T else None, look

def main():
    import numpy as np, torch
    from diffusers import AutoencoderKL, UNet2DConditionModel
    from transformers import WhisperFeatureExtractor, WhisperModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"; half = torch.float16 if dev == "cuda" else torch.float32
    faces = torch.load(f"{INPUT}/faces.pt", weights_only=False); S = torch.load(f"{INPUT}/sound.pt", weights_only=False); rnd = random.Random(SEED)
    vae = AutoencoderKL.from_pretrained(f"{MODELS}/vae").to(dev, half).eval(); net = UNet2DConditionModel(**{k: v for k, v in json.load(open(f"{MODELS}/musetalk.json")).items()}); net.load_state_dict(torch.load(f"{MODELS}/unet.pth", map_location="cpu", weights_only=True)); net = net.to(dev, half).eval(); ear = WhisperModel.from_pretrained(f"{MODELS}/whisper").encoder.to(dev, half).eval(); fe = WhisperFeatureExtractor.from_pretrained(f"{MODELS}/whisper")
    pos = torch.arange(50).float()[:, None]; div = torch.exp(torch.arange(0, 384, 2).float() * (-math.log(10000.) / 384)); pe = torch.zeros(50, 384); pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div); pe = pe.to(dev, half)
    top = torch.zeros(1, 1, 256, 256); top[:, :, :128] = 1; import cv2
    def latent(f):
        x = cv2.imdecode(np.frombuffer(f["jpg"], np.uint8), 1)[:, :, ::-1]; x1, y1, x2, y2 = f["box"]; x = torch.from_numpy(cv2.resize(x[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_LANCZOS4).copy()).permute(2, 0, 1)[None].float() / 255
        both = torch.cat([x * top, x]) * 2 - 1; z = vae.encode(both.to(dev, half)).latent_dist.sample() * vae.config.scaling_factor; return torch.cat([z[:1], z[1:]], 1)
    def hear(w, n):
        q = fe(w.numpy().astype(np.float32) / 32768, sampling_rate=16000, return_tensors="pt").input_features.to(dev, half); h = torch.stack(ear(q, output_hidden_states=True).hidden_states, 2)[0]; L = min(1500, len(w) * 50 // 16000); h = h[:L]; z = torch.zeros(4, *h.shape[1:], device=dev, dtype=half); h = torch.cat([z, h, z, z, z, z]); n = min(n, (len(h) - 10) // 2 + 1)
        return torch.stack([h[2 * i:2 * i + 10].flatten(0, 1) for i in range(n)])                                                       # コマごとに、前後0.1秒の音
    J = list(range(len(S))) if not ONLY else json.loads(ONLY); out, total, looks = [], 0, []; order = []
    while sum(S[i]["frames"] for i in order) < MINUTES * 1500: rnd.shuffle(J) if not ONLY else None; order += J; 
    say("顔", len(faces), "音声", len(S), "作る量", f"{MINUTES:.0f}分", dev); done = lambda: total / 1500 >= MINUTES
    with mp.get_context("spawn").Pool(max(1, os.cpu_count() - 1)) as pool, torch.no_grad():
        wait = []; t1 = time.time(); k = 0
        def take(most):
            nonlocal total
            while len(wait) > most:
                i, name, job = wait.pop(0); _, v, look = job.get(); looks.extend(look)
                if v is not None: c = S[i]; out.append({"video": torch.from_numpy(v), "text": c["text"], "chars": c["chars"], "kind": "talk", "src": c["src"], "who": f"合成 {name}", "held": bool(ONLY), "fake": True, "sound": i})
        for i in order:
            if done(): break
            c = S[i]
            if c["frames"] > 750: continue                                    # 30秒より長いものは使わない
            f = faces[rnd.randrange(len(faces))]; a = hear(c["wav"], c["frames"]); z = latent(f).expand(len(a), -1, -1, -1); g = []
            for b in range(0, len(a), BATCH):
                y = net(z[b:b + BATCH], torch.tensor([0], device=dev), encoder_hidden_states=a[b:b + BATCH] + pe).sample; x = vae.decode(y.to(half) / vae.config.scaling_factor).sample; g.append(((x / 2 + .5).clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy())
            g = np.concatenate(g); wait.append((i, f["name"], pool.apply_async(finish, ((k, f["jpg"], f["box"], g, SEED * 100003 + k),)))); k += 1; total += len(g); take(40)
            if k in (5, 50) or k % 400 == 0: say(f"  {k}個 {total / 1500:.1f}分 / 速さ {total / (time.time() - t1):.0f}コマ/秒 使える {len(out)}")
        take(0)
    if looks: w = min(x.shape[1] for x in looks); h = min(x.shape[0] for x in looks); q = [cv2.resize(x, (w, h)) for x in looks[:8]]; cv2.imwrite(f"{OUT}/look.jpg", np.vstack([np.hstack(q[i:i + 2]) for i in range(0, len(q) // 2 * 2, 2)]) if len(q) > 1 else q[0])
    torch.save(out, f"{OUT}/mouth.pt"); say("合成おわり", len(out), f"{sum(len(c['video']) for c in out) / 1500:.0f}分 {os.path.getsize(f'{OUT}/mouth.pt') / 1e9:.1f}GB")

if __name__ == "__main__": main()
