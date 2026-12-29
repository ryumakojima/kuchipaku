"""いまある材料（モデル・動画・文）を数えるだけ"""
import collections, glob, os, tarfile, tempfile
FILES = __FILES__
import torch
for f in sorted(glob.glob("/kaggle/input/**/*", recursive=True)):
    if os.path.isfile(f): print(f, f"{os.path.getsize(f) / 2**20:.0f}MB", flush=True)
for f in glob.glob("/kaggle/input/**/kuchipaku_state.bin", recursive=True):
    with tarfile.open(f) as t:
        n = t.getnames(); v = {os.path.basename(x) for x in n if x.startswith("data/videos/") and x.count("/") == 2}; print(f, len(n), "動画", len(v), sorted(v)[:3])
        d = tempfile.mkdtemp(); t.extract("data/cache/clips.pt", d, filter="data"); c = torch.load(d + "/data/cache/clips.pt", weights_only=False)["clips"]
        print("文", sum(map(len, c.values())), "動画あり", sum(a[0] in v for a in c), "/", len(c), "時刻あり", sum(bool(x.get("chars")) for y in c.values() for x in y), "1動画の文の数", collections.Counter(map(len, c.values())).most_common(4), flush=True)
