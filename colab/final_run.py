import csv, glob, json, os, shutil, subprocess, sys, tarfile, time
import torch
W = "/tmp/kuchi"; sys.path.insert(0, W); B = f"{W}/data"; OUT = f"{W}/out"; os.makedirs(OUT, exist_ok=True)
import kuchipaku as k
D = torch.load(f"{W}/chars.pt", weights_only=False)                  # もう出してある時刻を使う
for r in csv.DictReader(open(f"{B}/collect/clips.csv", encoding="utf-8")):
    p = f"{B}/videos/{os.path.splitext(r['file'])[0]}.json"
    if r["file"] in D: json.dump(D[r["file"]], open(p, "w", encoding="utf-8"), ensure_ascii=False)
    elif len(k.clean(r["text"])) > k.LIMIT + 1: json.dump([], open(p, "w"))
m = k.load_reader(f"{W}/ckpt/reader.pth")
clips = k.prepare(f"{B}/videos", f"{B}/cache", None, m, others=k.load_others(f"{B}/collect/clips.csv"))
clips = k.matching(m, clips, lambda c: not c["src"].startswith("http"))
b, a = k.train(m, clips, f"{B}/model.pt", epochs=14, lr=2e-5, patience=4, max_hours=1)
n = sum(float(r["sec"]) for r in csv.DictReader(open(f"{B}/collect/clips.csv", encoding="utf-8"))) / 60
json.dump({"at": int(time.time()), "target": 60, "minutes": round(n, 1), "clips": len(glob.glob(f"{B}/videos/*.mp4")), "finished": bool(a), "mode": "学習だけ", "blocked": False,
           "before": list(b.values())[0], "after": list(a.values())[0], "groups": {g: [b[g], a[g]] for g in b}}, open(f"{OUT}/summary.json", "w"))
shutil.copy(f"{B}/model.pt.txt", f"{OUT}/result.txt")
with tarfile.open(f"{OUT}/kuchipaku_state.bin", "w") as t: t.add(B, "data")
json.dump({"title": "kuchipaku-colab", "id": "ryumakojima/kuchipaku-colab", "licenses": [{"name": "other"}]}, open(f"{OUT}/dataset-metadata.json", "w"))
for _ in range(3):
    c = subprocess.run(["kaggle", "datasets", "version", "-p", OUT, "-m", "colab"], capture_output=True, text=True); print(c.stdout[-300:], c.stderr[-300:], flush=True)
    if c.returncode == 0: print("全部おわり"); sys.exit(0)
    time.sleep(60)
sys.exit(1)
