"""Colabのセルから: import requests; exec(requests.get("https://raw.githubusercontent.com/ryumakojima/kuchipaku/main/colab/own.py").text)
Driveの「口パク自分」の動画を今のモデルに読ませ、自分の口に合わせて学習する。動画も結果もDriveの中だけに置く"""
import glob, os, re, subprocess, sys, tarfile, time
from google.colab import drive, runtime, userdata
drive.mount("/content/drive", timeout_ms=3600000)
HOME = "/content/drive/MyDrive/口パク作業"; W = "/tmp/kuchi"; os.makedirs(f"{W}/ckpt", exist_ok=True)
os.environ.update(KAGGLE_API_TOKEN=userdata.get("KAGGLE_API_TOKEN"), MULTIVSR=f"{W}/multivsr", PYTHONUNBUFFERED="1")
sh = lambda c: subprocess.run(c, shell=True, check=True)
sh("pip install -q kaggle==2.2.6 openai-whisper einops linear-attention-transformer==0.19.1")
sh(f"rm -rf {W}/repo && git clone -q --depth 1 https://github.com/ryumakojima/kuchipaku {W}/repo && cp {W}/repo/colab/*.py {W}/repo/colab/script.txt {W}/")
sh(f"[ -d {W}/multivsr ] || git clone -q --depth 1 https://github.com/Sindhu-Hegde/multivsr {W}/multivsr")
if not os.path.exists(f"{W}/data/model.pt"):
    sh(f"kaggle datasets download ryumakojima/kuchipaku-colab -f kuchipaku_state.bin -p {W}/in && cd {W}/in && if [ -f kuchipaku_state.bin.zip ]; then unzip -q kuchipaku_state.bin.zip; fi")
    with tarfile.open(f"{W}/in/kuchipaku_state.bin") as t: t.extractall(W, filter="data")
for u, f in (("vtp-for-lip-reading/checkpoints/extended_train_data/feature_extractor.pth", "visual"), ("multivsr/model.pth", "reader")):
    if not os.path.exists(f"{W}/ckpt/{f}.pth"): sh(f"wget -q -O {W}/x.part https://www.robots.ox.ac.uk/~vgg/research/{u} && mv {W}/x.part {W}/ckpt/{f}.pth")
new = {}                                           # 同じ名前で入れ直した動画は、新しいほうだけ使う
for f in sorted(glob.glob("/content/drive/MyDrive/口パク自分/*.*"), key=os.path.getmtime): new[re.sub(r"[ _]?\(\d+\)$", "", os.path.basename(f).rsplit(".", 1)[0])] = f
log = ""
for n, f in new.items():
    print("=====", n, round(os.path.getsize(f) / 1e6), "MB", flush=True)
    r = subprocess.run(["python3", f"{W}/mine.py", f, f"{W}/mine_{n}", f"{W}/data/model.pt", f"{W}/script.txt"], capture_output=True, text=True)
    log += f"===== {n}\n" + r.stdout + (r.stderr[-1500:] if r.returncode else ""); print(log[-3000:], flush=True)
    open(f"{HOME}/自分_読み取り.txt", "w", encoding="utf-8").write(log)
    if os.path.exists(f"{W}/mine_{n}/sheet.jpg"): sh(f"cp '{W}/mine_{n}/sheet.jpg' '{HOME}/{n}.jpg'")
r = subprocess.run(["python3", f"{W}/own_train.py", HOME], capture_output=True, text=True)
open(f"{HOME}/自分_学習.txt", "w", encoding="utf-8").write(r.stdout + (r.stderr[-3000:] if r.returncode else "")); print(r.stdout, r.stderr[-1500:])
drive.flush_and_unmount(); print("自分の動画は終わり", r.returncode)
if subprocess.run(["pgrep", "-f", f"{W}/go.py"], capture_output=True).returncode == 0: exec(open(f"{W}/repo/colab/start.py", encoding="utf-8").read())      # 会見の学習が動いていれば、終わるまで見守る
elif r.returncode == 0: runtime.unassign()
