"""Colabで合成データを作る。1) 本物と同じ音声で少し作り、読唇モデルに読ませて口の動きが合っているか確かめる 2) 合格なら MINUTES 分作って、自分用のKaggleデータ kuchipaku-fake（非公開）に置く。顔はすべて、AIが作った実在しない大人。終わったらGPUを切る"""
import json, os, re, shutil, subprocess, sys, time
from google.colab import runtime, userdata
R = "/content/repo/colab"; P, MT, C, F, U = "/content/prep", "/content/mt", "/content/chk", "/content/fake", "/content/upfake"; ME = "ryumakojima"; WANT = os.environ.get("MINUTES", "180")
os.environ.update(KAGGLE_API_TOKEN=userdata.get("KAGGLE_API_TOKEN"), PYTHONUNBUFFERED="1", INPUT=P, MODELS=MT, TASK="/content/face.task")
[os.makedirs(d, exist_ok=True) for d in (P, MT, C, F, U)]; sh = lambda c: subprocess.run(c, shell=True).returncode; rd = lambda n: open(f"{R}/{n}", encoding="utf-8").read(); tail = lambda f: open(f, errors="replace").read().replace("\r", "\n")[-300:].strip()

def run(f, **env):
    p = subprocess.Popen([sys.executable, "-u", f], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, **env}); log = []
    for l in p.stdout:
        log.append(l)
        if l.startswith(("[", "普段", "学習した人", "Traceback")) or "Error" in l: print(l[:260].rstrip(), flush=True)
    if p.wait(): print("".join(log[-25:])[-2500:], flush=True); raise SystemExit(f"{f} が止まりました")
    return "".join(log)

def show(f):
    from IPython.display import Image, display
    if os.path.exists(f): import cv2; x = cv2.imread(f); cv2.imwrite("/content/s.jpg", cv2.resize(x, None, fx=.5, fy=.5)); display(Image("/content/s.jpg"))

try:
    sh("pip install -q kaggle==2.2.6 mediapipe diffusers accelerate > /dev/null 2>&1"); sh("wget -q -O /content/face.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task")
    for f in ("faces", "sound", "real"):
        if not os.path.exists(f"{P}/{f}.pt"): sh(f"kaggle kernels output {ME}/kuchipaku-prep -p {P} --file-pattern '^{f}[.]pt$' > /tmp/p.txt 2>&1")
        assert os.path.exists(f"{P}/{f}.pt"), f"{f}.pt がありません " + tail("/tmp/p.txt")
    from huggingface_hub import hf_hub_download as get
    for repo, files, to in (("TMElyralab/MuseTalk", ["musetalkV15/musetalk.json", "musetalkV15/unet.pth"], ""), ("stabilityai/sd-vae-ft-mse", ["config.json", "diffusion_pytorch_model.safetensors"], "vae"), ("openai/whisper-tiny", ["config.json", "model.safetensors", "preprocessor_config.json"], "whisper")):
        os.makedirs(f"{MT}/{to}", exist_ok=True)
        for f in files: q = f"{MT}/{to}/{os.path.basename(f)}"; os.path.exists(q) or os.symlink(get(repo, f), q)
    print("材料がそろいました", flush=True)
    import torch
    real = torch.load(f"{P}/real.pt", weights_only=False); open("/tmp/fake.py", "w", encoding="utf-8").write(rd("fake.py"))
    if not os.path.exists("/content/pass"):
        run("/tmp/fake.py", OUT=C, ONLY=json.dumps([c["sound"] for c in real]), MINUTES=str(sum(len(c["video"]) for c in real) / 1500 + 5)); show(f"{C}/look.jpg")
        fk = torch.load(f"{C}/mouth.pt", weights_only=False); seen = set(); fk = [c for c in fk if not (c["sound"] in seen or seen.add(c["sound"]))]; torch.save(fk + [{**c, "held": False, "who": "本物"} for c in real], f"{C}/mouth.pt"); print("くらべる: 合成", len(fk), "/ 本物", len(real), "（下の「普段の話」が合成、「学習した人」が本物）", flush=True)
        sh(f"kaggle datasets download {ME}/kuchipaku-ctc -p /content/ctc_u --unzip > /tmp/d.txt 2>&1"); open("/tmp/ctc.py", "w", encoding="utf-8").write(rd("ctc.py").replace("__FILES__", repr({"big.py": rd("big.py")}), 1)); os.makedirs("/content/ctc_o", exist_ok=True)
        # 読唇モデルは古い transformers が要るので、別の場所に入れて、合成の道具とぶつからないようにする
        sh("pip install -q --no-deps --target /content/old 'transformers==4.53.3' 'huggingface-hub==0.36.2' 'tokenizers>=0.21,<0.22' > /dev/null 2>&1; pip install -q einops python_speech_features librosa deepspeed sentencepiece pykakasi > /dev/null 2>&1")
        log = run("/tmp/ctc.py", INPUT=C, OUT="/content/ctc_o", RESUME="/content/ctc_u/ctc.pt", ONLY_TEST="1", NOSETUP="1", PYTHONPATH="/content/old")
        ok = int(re.search(r"もとのモデル 普段の話: .*良かった (\d+)%", log).group(1)); print("合成の口が、音声と合っていると読唇モデルが感じた割合", ok, "%", flush=True)
        if ok < 65: raise SystemExit("口の動きが合っていないので、大量には作りません")
        open("/content/pass", "w").close()
    log = run("/tmp/fake.py", OUT=F, MINUTES=WANT, SEED="1"); show(f"{F}/look.jpg")
    shutil.copy(f"{F}/mouth.pt", f"{U}/mouth.pt"); json.dump({"title": "kuchipaku-fake", "id": f"{ME}/kuchipaku-fake", "licenses": [{"name": "other"}]}, open(f"{U}/dataset-metadata.json", "w"))
    if sh(f"kaggle datasets version -p {U} -m '合成' > /tmp/u.txt 2>&1") or "rror" in tail("/tmp/u.txt"): sh(f"kaggle datasets create -p {U} > /tmp/u.txt 2>&1")
    print("保存:", tail("/tmp/u.txt"), flush=True)
finally:
    print("GPUを切ります", flush=True); time.sleep(20); runtime.unassign()
