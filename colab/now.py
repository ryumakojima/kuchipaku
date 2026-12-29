"""Colabで、場面の切り出し（takes.py）→ 文字起こしと学習（long.py）→ Kaggleの自分用データに戻す、までを続けて行う。start.py から JOB = {"LONG": "1"} で動く"""
import glob, json, os, subprocess, sys, tarfile, time
W = "/tmp/kuchi"; R = f"{W}/repo/colab"; IN = f"{W}/inp"; OUT = f"{W}/out"; ME = "ryumakojima"
sh = lambda c, **e: subprocess.run(c, shell=True, check=True, env={**os.environ, **e})
rd = lambda n: open(f"{R}/{n}", encoding="utf-8").read(); files = lambda *n: repr({x: rd(x) for x in n})
sh(f"rm -rf {IN} {OUT} {W}/takes {W}/feat*.pt; mkdir -p {IN}/state {IN}/takes {OUT}; {sys.executable} -m pip install -q kaggle==2.2.6")
sh(f"cd {IN}/state && kaggle datasets download {ME}/kuchipaku-colab -f kuchipaku_state.bin -p . && if [ -f kuchipaku_state.bin.zip ]; then unzip -q kuchipaku_state.bin.zip && rm kuchipaku_state.bin.zip; fi")
print("準備OK / CPU", os.cpu_count(), flush=True)
if float(os.environ.get("HOURS", 0.8)) > 0:
    open(f"{W}/takes_run.py", "w", encoding="utf-8").write(rd("takes.py").replace("__FILES__", files("titles.json", "more.py"), 1).replace("__PARTS__", "1", 1).replace("__PART__", "0", 1))
    sh(f"{sys.executable} -u {W}/takes_run.py", INPUT=IN, OUT=f"{IN}/takes", HOURS=os.environ.get("HOURS", "0.8"), REV="1")
for i in range(4):                                        # Kaggleの4台がもう終わっていれば、そのぶんも使う
    c = subprocess.run(["kaggle", "kernels", "status", f"{ME}/kuchipaku-t{i}"], capture_output=True, text=True).stdout
    if "COMPLETE" in c.upper(): os.makedirs(f"{IN}/t{i}", exist_ok=True); print(f"t{i} も使う", subprocess.run(["kaggle", "kernels", "output", f"{ME}/kuchipaku-t{i}", "-p", f"{IN}/t{i}"], capture_output=True, text=True).stdout[-200:], flush=True)
open(f"{W}/long_run.py", "w", encoding="utf-8").write(rd("long.py").replace("__FILES__", files("kuchipaku.py"), 1))
sh(f"{sys.executable} -u {W}/long_run.py", INPUT=IN, OUT=OUT, LONG=W)
json.dump({"title": "kuchipaku-colab", "id": f"{ME}/kuchipaku-colab", "licenses": [{"name": "other"}]}, open(f"{OUT}/dataset-metadata.json", "w"))
for _ in range(4):
    c = subprocess.run(["kaggle", "datasets", "version", "-p", OUT, "-m", "colab"], capture_output=True, text=True); print(c.stdout[-300:], c.stderr[-300:], flush=True)
    if c.returncode == 0: print("Kaggleに戻しました。全部おわり", flush=True); break
    time.sleep(60)
else: sys.exit("Kaggleに戻せませんでした")
