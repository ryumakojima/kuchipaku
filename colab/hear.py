"""GPUの枠が戻るまでの間に、文字起こしと口の特徴をCPUで作っておく（4台で手分け）。結果は hear.bin"""
import csv, glob, os, re, subprocess, sys, tarfile, time
FILES = __FILES__; PART = "__SLOT__"[-1]; R_ = os.environ.get("REPO", "/tmp/repo")
if not os.path.exists(R_): subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/ryumakojima/kuchipaku", R_], check=True)
exec(compile(open(f"{R_}/colab/daily.py", encoding="utf-8").read().rsplit('if __name__ == "__main__"', 1)[0].replace("__FILES__", "{}", 1), "daily.py", "exec"), globals())
def swap(s, a, b): assert s.count(a) == 1, a; return s.replace(a, b)
ASR = swap(swap(ASR, 'device="cuda", compute_type="float16"', 'device="cpu", compute_type="int8", cpu_threads=2'), "LIM = 1.7", "LIM = 5.5").replace("i % 500", "i % 50")
FEAT = re.sub(r"CP = 2 if .*? else 1", "CP = 1", swap(FEAT, "LIM = 3.2", "LIM = float(os.environ['FEAT_HOURS'])")).replace("i % 500", "i % 50").replace('f"/feat{r}.pt"', 'f"/feat" + os.environ["PART"] + f"_{r}.pt"').replace("import torch\n", "import torch; torch.set_num_threads(1)\n", 1)

def spread(code, name, exe, n, *a):
    open(f"{W}/{name}.py", "w", encoding="utf-8").write(code); ps = [subprocess.Popen([exe, "-u", f"{W}/{name}.py", str(r), str(n), *a], env={**os.environ, "KUCHI": W, "PART": PART, "OMP_NUM_THREADS": str(max(1, os.cpu_count() // n))}) for r in range(n)]
    assert not any([p.wait() for p in ps]), name + " が止まりました"

def main():
    setup(); V = f"{W}/kvenv"; sys.path.insert(0, W)
    for f in glob.glob(f"{INPUT}/**/takes.bin", recursive=True):
        with tarfile.open(f) as t: t.extractall(W, filter="data")
    say("場面", len(glob.glob(f"{TK}/*.mp4")), "個 / CPU", os.cpu_count())
    sh(f"{sys.executable} -m uv venv -q --clear --python 3.12 {V} && {sys.executable} -m uv pip install -q --python {V}/bin/python faster-whisper==1.2.1 'av<17'"); sh(f"{V}/bin/python -c \"from faster_whisper import WhisperModel as M; M('large-v3-turbo', device='cpu', compute_type='int8')\"")
    S = [f for f in glob.glob(f"{INPUT}/**/kuchipaku_state.bin", recursive=True) if "kuchipaku-n" not in f]
    with tarfile.open(max(S, key=os.path.getmtime)) as t: t.extract("data/model.pt", W, filter="data")
    import torch; fr = torch.load(f"{BASE}/model.pt", map_location="cpu", weights_only=False).get("framing", "wide"); say("切り出し方", fr)
    def pack():
        with tarfile.open(f"{OUT}/hear.bin", "w") as t:
            for f in glob.glob(f"{TK}/*.asr") + glob.glob(f"{W}/feat*.pt"): t.add(f, os.path.relpath(f, W))
    spread(ASR, "asr", f"{V}/bin/python", 2, TK); pack(); say("文字起こしが終わりました", len(glob.glob(f"{TK}/*.asr")))
    os.environ["FEAT_HOURS"] = str(max(1, 10.7 - (time.time() - T0) / 3600)); spread(FEAT, "feat", sys.executable, os.cpu_count(), TK, fr); pack(); say("全部おわり", len(glob.glob(f"{W}/feat*.pt")))

if __name__ == "__main__": main()
