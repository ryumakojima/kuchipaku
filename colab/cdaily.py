"""ColabのGPUで、会見を減らした学習（colab/daily.py）をする。セルから %run で呼ぶ。途中で切れても、もう一度動かせば続きから
途中経過と結果は、自分用のKaggleデータ kuchipaku-models（非公開）に置く。顔の動画は置かない"""
import glob, json, os, re, shutil, subprocess, sys, tarfile, threading, time
from google.colab import userdata
R = "/content/repo"; W = "/tmp/kuchi"; I = "/content/in"; O = "/content/out"; U = "/content/up"; ME = "ryumakojima"
os.environ.update(KAGGLE_API_TOKEN=userdata.get("KAGGLE_API_TOKEN"), REPO=R, KUCHI=W, INPUT=I, OUT=O, MULTIVSR=f"{W}/multivsr", PYTHONUNBUFFERED="1"); os.environ.setdefault("TRAIN_HOURS", "2")
for d in (f"{W}/takes", f"{W}/ckpt", f"{W}/data", I, O, U): os.makedirs(d, exist_ok=True)
sh = lambda c, ok=False: subprocess.run(c, shell=True, check=not ok).returncode
import torch; assert torch.cuda.is_available(), "ランタイムのタイプを GPU にしてください"
sh("pip install -q kaggle==2.2.6"); print(torch.cuda.get_device_name(0), "CPU", os.cpu_count(), flush=True)

def out(k, *files):
    """Kaggleの自動運転の結果を持ってくる。まだ動いているものは飛ばす"""
    d = f"{I}/{k}"; os.makedirs(d, exist_ok=True)
    for f in files:
        if not os.path.exists(f"{d}/{f}"): sh(f"kaggle kernels output {ME}/kuchipaku-{k} -p {d} --file-pattern '^{re.escape(f)}$' > /dev/null 2>&1", True)
    return [f for f in files if os.path.exists(f"{d}/{f}")]
print("前の結果:", out("q", "kuchipaku_state.bin"), out("n", "long.pt"), [out(f"talk{i}", "takes.bin", "takes.csv", "credits.csv") for i in range(4)], [out(f"hear{i}", "hear.bin") for i in range(4)], flush=True)
sh(f"kaggle datasets download {ME}/kuchipaku-models -p {U} --unzip > /dev/null 2>&1", True)      # 前回の途中経過（はじめてなら、ない）
if os.path.exists(f"{U}/hear.bin"): os.makedirs(f"{I}/mine", exist_ok=True); shutil.copy(f"{U}/hear.bin", f"{I}/mine/hear.bin"); print("前回の続きから", flush=True)

def save(note):
    json.dump({"title": "kuchipaku-models", "id": f"{ME}/kuchipaku-models", "licenses": [{"name": "other"}]}, open(f"{U}/dataset-metadata.json", "w"))
    if sh(f"kaggle datasets version -p {U} -m '{note}' > /tmp/up.txt 2>&1", True) or "rror" in open("/tmp/up.txt").read(): sh(f"kaggle datasets create -p {U} > /tmp/up.txt 2>&1", True)
    print("保存:", note, open("/tmp/up.txt").read()[-150:].strip(), flush=True)

code = open(f"{R}/colab/daily.py", encoding="utf-8").read().rsplit('if __name__ == "__main__"', 1)[0].replace("__FILES__", "{}", 1).replace("__SLOT__", "colab", 1)
g = {"__name__": "daily"}; exec(compile(code, "daily.py", "exec"), g); g["setup"]()
for f in glob.glob(f"{I}/**/takes.bin", recursive=True) + glob.glob(f"{I}/**/hear.bin", recursive=True):
    with tarfile.open(f) as t: t.extractall(W, filter="data")
have = set()
for f in glob.glob(f"{W}/feat*.pt"): have |= set(torch.load(f, weights_only=False))
all_ = [os.path.basename(f) for f in glob.glob(f"{W}/takes/*.mp4")]; todo = [f for f in all_ if f not in have]; left = [f for f in all_ if not os.path.exists(f"{W}/takes/{f[:-4]}.asr")]
print(f"場面 {len(all_)} 個 / 文字起こしの残り {len(left)} / 口の特徴の残り {len(todo)}", flush=True); json.dump(todo, open(f"{W}/todo.json", "w"))

def pack(note):
    with tarfile.open(f"{U}/hear.bin", "w") as t:
        for f in glob.glob(f"{W}/takes/*.asr") + glob.glob(f"{W}/feat*.pt"): t.add(f, os.path.relpath(f, W))
    save(note)
if todo or left:
    with tarfile.open(f"{I}/q/kuchipaku_state.bin") as t: t.extract("data/model.pt", W, filter="data")
    fr = torch.load(f"{W}/data/model.pt", map_location="cpu", weights_only=False).get("framing", "wide"); F = g["FEAT"]
    for a, b in ((r"CP = 2 if .*? else 1", "import json; TODO = set(json.load(open(os.environ['KUCHI'] + '/todo.json'))); CP = 1"), (r"i % 500 == 0", "i % 100 == 0"), (re.escape('f"/feat{r}.pt"'), "f'/feat9{int(time.time())}_{r}.pt'")): F, n = re.subn(a, lambda m: b, F); assert n == 1, a
    a = '[r::n]):'; assert F.count(a) == 1 and F.count('sorted(glob.glob(d + "/*.mp4")') == 1; F = F.replace('sorted(glob.glob(d + "/*.mp4")', 'sorted([z for z in glob.glob(d + "/*.mp4") if os.path.basename(z) in TODO]')
    a = "    except Exception as e: print(f, str(e)[-200:])"; assert F.count(a) == 1; F = F.replace(a, a + "\n    if i % 150 == 149: torch.save(out, os.environ['KUCHI'] + f'/feat8_{r}.pt')")
    open(f"{W}/feat.py", "w", encoding="utf-8").write(F); T = threading.Thread(target=g["hear"]) if left else None; T and T.start()
    N = 4 if os.cpu_count() >= 8 and torch.cuda.get_device_properties(0).total_memory > 20 * 2**30 else 2; P = [subprocess.Popen([sys.executable, "-u", f"{W}/feat.py", str(r), str(N), f"{W}/takes", fr], env=dict(os.environ)) for r in range(N)] if todo else []; last = time.time()
    while any(p.poll() is None for p in P) or (T and T.is_alive()):
        time.sleep(10)
        if time.time() - last > 1500: last = time.time(); pack("途中")
    assert not any(p.returncode for p in P), "口の特徴が止まりました"
    for f in glob.glob(f"{W}/feat8_*.pt"): os.remove(f)
    pack("文字起こしと口の特徴")
g["main"]()
for f in ("daily.pt", "talk.pt"): os.path.exists(f"{O}/{f}") and shutil.copy(f"{O}/{f}", U)
save("学習の結果"); print("Colabはここまで", flush=True)
