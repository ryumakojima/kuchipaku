"""言語モデルで候補を並べ直すと、どれだけ誤りが減るかを測る（学習に使っていない人の動画と、自分の動画）"""
import glob, json, os, sys
import numpy as np, torch
W = "/tmp/kuchi"; sys.path.insert(0, W); os.environ["MULTIVSR"] = f"{W}/multivsr"
import kuchipaku as k
from transformers import AutoTokenizer, AutoModelForCausalLM
NAME = "ku-nlp/gpt2-small-japanese-char"; tk = AutoTokenizer.from_pretrained(NAME); lm = AutoModelForCausalLM.from_pretrained(NAME).half().cuda().eval()
BASE = f"{W}/data"; model = k.load_reader(f"{BASE}/model.pt").eval()
src = k.load_others(f"{BASE}/collect/clips.csv"); cache = torch.load(f"{BASE}/cache/clips.pt", weights_only=False)
val = k.split([{**c, "src": src[n[0]]} for n, cs in cache["clips"].items() if n[0] in src for c in cs])[1][:160]
vis = k.load_visual(f"{W}/ckpt/visual.pth"); S = [k.clean(l) for l in open(f"{W}/script.txt", encoding="utf-8") if l.strip()]; mine = []
for d in sorted(glob.glob(f"{W}/mine_*")):
    g = json.load(open(f"{d}/seg.json")); o = json.load(open(f"{d}/own.json")); F = np.load(f"{d}/faces.npy")
    mine += [{"feats": [k.features(vis, F[max(0, a - 4):b + 5])], "text": S[j]} for i, ((a, b), j) in enumerate(zip(g["audio" if g["voice"] else "mouth"], o)) if o.count(j) == 1]
@torch.no_grad()
def lips(c, t):
    X, M, Y = k.batchify([{"feats": c["feats"], "text": t}], False)
    return -k.loss_of(model, [{"feats": c["feats"], "text": t}], False).item() * int((Y[0, len(k.PROMPT):] != -100).sum())
@torch.no_grad()
def words(ts):
    out = []
    for t in ts:
        i = torch.tensor([[tk.bos_token_id or tk.cls_token_id] + tk(t, add_special_tokens=False).input_ids + [tk.eos_token_id or tk.sep_token_id]]).cuda()
        p = lm(i).logits[0, :-1].float().log_softmax(-1); out.append(p.gather(1, i[0, 1:, None]).sum().item())
    return out
def table(cs):
    R = []
    for c in cs:
        t = k.read(model, c["feats"][0], beam=24, n=24) or [""]
        R.append((c["text"], t, np.array([lips(c, x) if x else -99 for x in t]), np.array(words(t)), np.array([len(x) for x in t])))
    return R
def cer(R, a, b, show=False):
    e = n = 0
    for ref, t, L, G, N in R:
        h = t[int(np.argmax(L + a * G + b * N))]; e += k.cer(ref, h); n += len(ref)
        if show: print("   ", ref, "→", t[0], "⇒", h)
    return 100 * e / n
grid = [(a, b) for a in np.arange(0, 1.55, .1) for b in np.arange(-1, 5.1, .5)]
V, O = table(val), table(mine); best = lambda R: min(grid, key=lambda g: cer(R, *g))
first = lambda R: 100 * sum(k.cer(r[0], r[1][0]) for r in R) / sum(len(r[0]) for r in R)
oracle = lambda R: 100 * sum(min(k.cer(r[0], x) for x in r[1]) for r in R) / sum(len(r[0]) for r in R)
h = len(V) // 2; ga, gb = best(V[:h]), best(V[h:])
print(f"他人 {len(V)}文: そのまま {first(V):.1f}% / 並べ直し(片方で決めてもう片方で測る) {(cer(V[h:], *ga) + cer(V[:h], *gb)) / 2:.1f}% / 候補の中の最良 {oracle(V):.1f}%  重み {ga} {gb}")
g = best(V); print(f"自分 {len(O)}文: そのまま {first(O):.1f}% / 並べ直し {cer(O, *g):.1f}% / 候補の中の最良 {oracle(O):.1f}%  重み {g}"); cer(O, *g, show=True)
