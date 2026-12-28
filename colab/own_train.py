"""mine.py が文ごとに区切った自分の動画で、今のモデルを自分の口に合わせる: python own_train.py 結果の置き場"""
import csv, glob, json, os, random, shutil, sys
import numpy as np, torch
W = os.environ.get("KUCHI", "/tmp/kuchi"); sys.path.insert(0, W)
import kuchipaku as k
HOME, BASE = sys.argv[1], f"{W}/data"; TEST = {4, 9, 14, 19}                    # 5・10・15・20文目は、学習に使わず確認だけに使う
S = [k.clean(l) for l in open(f"{W}/script.txt", encoding="utf-8") if l.strip()]
vis = k.load_visual(f"{W}/ckpt/visual.pth"); model = k.load_reader(f"{BASE}/model.pt"); own = []
for d in sorted(glob.glob(f"{W}/mine_*")):
    if not os.path.exists(f"{d}/own.json"): continue
    g = json.load(open(f"{d}/seg.json")); o = json.load(open(f"{d}/own.json")); F = np.load(f"{d}/faces.npy")
    P = []
    for (a, b), j in zip(g["audio" if g["voice"] else "mouth"], o):
        if P and P[-1][2] == j: P[-1] = [P[-1][0] if a - P[-1][1] < 32 else a, b, j]      # 短い間なら1つの文の途中、長い間なら言い直し
        else: P.append([a, b, j])
    for i, (a, b, j) in enumerate(P):
        f = F[max(0, a - 4):b + 5]; r = random.Random(i)
        x = [k.features(vis, f)] + [k.features(vis, f, flip=q % 2 == 1, dx=r.randint(-6, 6), dy=r.randint(-6, 6), gain=r.uniform(.75, 1.25)) for q in range(1, 8)]
        own.append({"feats": [y.half() for y in x], "text": S[j], "src": "声あり" if g["voice"] else "口パク", "j": j})
val = [c for c in own if c["j"] in TEST]; mine = [c for c in own if c["j"] not in TEST]
assert len(mine) >= 8 and val, f"使える文が足りません（学習 {len(mine)} / 確認 {len(val)}）"
src = k.load_others(f"{BASE}/collect/clips.csv"); cache = torch.load(f"{BASE}/cache/clips.pt", weights_only=False); k.FRAMING = cache["framing"]
rest = [{**c, "src": src[n[0]]} for n, cs in cache["clips"].items() if src.get(n[0], "").startswith("http") and src[n[0]] not in k.HELD for c in cs]
random.Random(0).shuffle(rest); rest = rest[:len(mine) * 3]                        # ほかの人の文も混ぜて、忘れないようにする
sets = {s: [c for c in val if c["src"] == s] for s in ("声あり", "口パク")}
def show(t):
    for s, cs in sets.items():
        if not cs: continue
        print(f"[{t}] {s}: 誤り率 {k.score(model, cs):.1f}%（{len(cs)}文）")
        for c in cs: print("   正解:", c["text"], "→", (k.read(model, c["feats"][0], n=1) or ["(なし)"])[0], flush=True)
print(f"自分の文 学習 {len(mine)} / 確認 {len(val)} / ほかの人 {len(rest)}"); print(f"自分の全部の文（学習前）: 誤り率 {k.score(model, own):.1f}%（{len(own)}文）", flush=True); show("学習前")
k.split = lambda _: (mine * 3 + rest, val)
k.train(model, mine + val, f"{W}/own.pt", epochs=25, lr=5e-5, patience=6, max_hours=1)
show("学習後"); shutil.copy(f"{W}/own.pt", f"{HOME}/自分用モデル.pt")
