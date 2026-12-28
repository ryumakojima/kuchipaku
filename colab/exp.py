"""Colabのセルから: 集めた文で、学習のやり方を比べる（動画もDriveも使わない）"""
import os, subprocess
from google.colab import runtime, userdata
W = "/tmp/kuchi"; os.makedirs(f"{W}/ckpt", exist_ok=True)
os.environ.update(KAGGLE_API_TOKEN=userdata.get("KAGGLE_API_TOKEN"), MULTIVSR=f"{W}/multivsr", PYTHONUNBUFFERED="1")
def sh(c): subprocess.run(c, shell=True, check=True)
sh("pip install -q kaggle==2.2.6 openai-whisper einops linear-attention-transformer==0.19.1")
sh(f"rm -rf {W}/repo && git clone -q --depth 1 https://github.com/ryumakojima/kuchipaku {W}/repo && cp {W}/repo/colab/*.py {W}/")
sh(f"[ -d {W}/multivsr ] || git clone -q --depth 1 https://github.com/Sindhu-Hegde/multivsr {W}/multivsr")
sh(f"[ -f {W}/ckpt/reader.pth ] || (wget -q -O {W}/x.part https://www.robots.ox.ac.uk/~vgg/research/multivsr/model.pth && mv {W}/x.part {W}/ckpt/reader.pth)")
sh(f"[ -d {W}/data ] || (kaggle kernels output ryumakojima/kuchipaku-k -p {W}/in --file-pattern '^kuchipaku_state[.]bin$' > /dev/null && tar xf {W}/in/kuchipaku_state.bin -C {W} data/cache data/collect data/model.pt)")
p = subprocess.Popen(["python3", f"{W}/exp_run.py"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
with open(f"{W}/exp.txt", "a") as f:
    for l in p.stdout: print(l, end="", flush=True); f.write(l); f.flush()
