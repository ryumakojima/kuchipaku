"""東北ずん子プロジェクトのマルチモーダルデータベース（©SSS、非商用の研究用）を、学習に使う口元の 88×88 の白黒の映像にする（ColabのCPU）
データの場所は、ログインして規約に同意した本人のノートブックからだけ渡す（ここには書かない）。元の映像は残さず、外にも出さない。作った mouth.pt も公開しない
ZBASE = 置き場所、ZLIST = 「人|フォルダ|名前」を , でつないだもの"""
import glob, json, multiprocessing as mp, os, random, re, shutil, subprocess, sys, time
W = os.environ.get("WORK", "/content/zw"); OUT = os.environ.get("OUT", "/content/zout"); IDX = (5, 411, 199, 187); T0 = time.time(); say = lambda *a: print(f"[{(time.time() - T0) / 60:.0f}分]", *a, flush=True)
NAMES = {"zundamon": "ずんだもん", "itako": "東北イタコ", "metan": "四国めたん", "sora": "九州そら", "usagi": "中国うさぎ"}; ENDS = set("aiueoAIUEO") | {"N", "cl", "Q"}

def texts():
    """文の番号 → 文。ふりがなと読みは外す"""
    T = {}
    for u in ("ita-corpus/main/emotion_transcript_utf8.txt", "ita-corpus/main/recitation_transcript_utf8.txt", "rohan4600/main/Rohan4600_transcript_utf8.txt"):
        r = subprocess.run(["curl", "-sfL", f"https://raw.githubusercontent.com/mmorise/{u}"], capture_output=True); n = 0
        for l in r.stdout.decode("utf-8", "replace").splitlines():
            m = re.match(r"\s*([A-Za-z]+\d*)_(\d+)\s*:\s*([^,]+)", l)
            if m: T[(re.sub(r"\d+$", "", m[1]).lower(), int(m[2]))] = re.sub(r"[(（][^)）]*[)）]", "", m[3]).strip(); n += 1
        print("文", u.split("/")[-1], n, flush=True)
    return T

def timing(text, lab):
    """文の1文字ずつに、話している時刻をつける。単語ごとの音の数と、音のラベルの時刻から"""
    import pykakasi
    k = globals().setdefault("KK", pykakasi.kakasi()); P = [(float(a) / 1e7, float(b) / 1e7, p) for a, b, p in (l.split()[:3] for l in lab.splitlines() if len(l.split()) >= 3)]; talk = [x for x in P if x[2] not in ("sil", "pau", "sp", "silB", "silE", "xx")]
    if not talk: return None
    M, s = [], None
    for a, b, p in talk:
        s = a if s is None else s
        if p in ENDS: M.append((s, b)); s = None
    if s is not None: M.append((s, talk[-1][1]))
    text = re.sub(r"[\s、。，．,.!?！？「」『』…・〜～（）()\"”“―—]", "", text); words = [(x["orig"], max(1, len(re.sub("[ァィゥェォャュョヮ]", "", x["kana"])))) for x in k.convert(text) if x["orig"]]; n = sum(c for _, c in words)
    if not n or abs(n - len(M)) > max(3, .25 * n): return None                       # 読みが合わない文は使わない
    at = lambda q: (lambda i: M[i][0] + (q * len(M) / n - i) * (M[i][1] - M[i][0]))(min(len(M) - 1, int(q * len(M) / n))); out, done = [], 0
    for w, c in words:
        for i, ch in enumerate(w): out.append([ch, at(done + c * i / len(w)), at(done + c * (i + 1) / len(w) - 1e-6), i == 0])
        done += c
    return out

def clip(job):
    v, c, lab, text, who, src = job
    try:
        import cv2, numpy as np
        q = timing(text, open(lab, encoding="utf-8", errors="replace").read())
        if not q: return "読みが合わない", None
        L = np.loadtxt(c, delimiter=",", usecols=range(1434), ndmin=2).reshape(-1, 478, 3)[:, list(IDX), :2]; cap = cv2.VideoCapture(v); fps = cap.get(5) or 30; X = []
        while True:
            ok, x = cap.read()
            if not ok: break
            X.append(x)
        n = min(len(X), len(L)); a, b = max(0, q[0][1] - .3), min(n / fps, q[-1][2] + .3)
        if n < 15 or b - a < .5: return "短い", None
        out = []
        for t in np.arange(a, b, 1 / 25):
            i = min(n - 1, round(t * fps)); p = L[i]; lo, hi = p.min(0), p.max(0); cx, cy, s = int((lo[0] + hi[0]) / 2), int((lo[1] + hi[1]) / 2), max(8, int((hi - lo).max() / 2)); z = X[i][max(0, cy - s):cy + s, max(0, cx - s):cx + s]
            if not z.size: return "目印がおかしい", None
            out.append(cv2.cvtColor(cv2.resize(z, (88, 88), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
        return "", {"video": np.stack(out), "chars": [[h, x - a, y - a, w] for h, x, y, w in q], "text": "".join(h[0] for h in q), "src": src, "who": who, "kind": "talk", "held": False}
    except Exception as e: return "エラー " + repr(e)[:80], None

def grab(e):
    """1組を落として、開く"""
    who, d, f = e; D = f"{W}/{who}_{f}"; os.makedirs(D, exist_ok=True)
    for k in ("picture", "label"):
        z = f"{D}/{k}.zip"
        if subprocess.run(["curl", "-sf", "--retry", "3", "-o", z, f"{os.environ['ZBASE']}/{who}/{d}/{f}_{k}.zip"]).returncode: return e, D, f"落とせない {k}"
        subprocess.run(["unzip", "-q", "-o", z, "-d", f"{D}/{k}"]); os.remove(z)
    return e, D, ""

def main():
    import numpy as np, torch
    from multiprocessing.pool import ThreadPool
    from collections import Counter
    subprocess.run(f"{sys.executable} -m pip install -q pykakasi", shell=True); os.makedirs(W, exist_ok=True); os.makedirs(OUT, exist_ok=True); T = texts(); E = [tuple(x.split("|")) for x in os.environ["ZLIST"].split(",")]; N = int(os.environ.get("ROHAN", 1500)); num = lambda p: int(re.findall(r"\d+", os.path.basename(p).rsplit(".", 1)[0])[-1]); R, why, got = [], Counter(), Counter()
    with mp.get_context("fork").Pool(os.cpu_count()) as pool:
        for (who, d, f), D, bad in ThreadPool(3).imap_unordered(grab, E):
            if bad: say(who, f, bad); continue
            V = {num(x): x for x in glob.glob(f"{D}/picture/**/*.mp4", recursive=True)}; C = {num(x): x for x in glob.glob(f"{D}/picture/**/*.csv", recursive=True)}; B = {num(x): x for x in glob.glob(f"{D}/label/**/*.lab", recursive=True)}; kind = "rohan" if "ROHAN" in f else "emotion" if "emotion" in f else "recitation" if "recitation" in f else "?"; J = [(V[i], C[i], B[i], T[(kind, i)], "SSS " + NAMES.get(who, who), f"SSS/{who}/{f}") for i in sorted(V) if i in C and i in B and (kind, i) in T]
            if kind == "rohan": random.Random(0).shuffle(J); J = J[:N]
            m = 0
            for w, r in pool.imap_unordered(clip, J, chunksize=4):
                if r: r["video"] = torch.from_numpy(r["video"]); R.append(r); m += len(r["video"]) / 1500
                else: why[w] += 1
            got[NAMES.get(who, who)] += m; say(who, f, "映像", len(V), "文と合った", len(J), f"→ {m:.0f}分"); shutil.rmtree(D)
    torch.save(R, f"{OUT}/mouth.pt"); say("できた", len(R), "文", {k: f"{v:.0f}分" for k, v in got.items()}, f"{os.path.getsize(f'{OUT}/mouth.pt') / 1e9:.1f}GB", "使わなかった", dict(why.most_common(6)))
    for r in random.Random(1).sample(R, min(4, len(R))): print("例", r["who"], r["src"].split("_")[-1], r["text"][:30], [(q[0], round(q[1], 2)) for q in r["chars"][:6]], len(r["video"]))
    import cv2; cv2.imwrite(f"{OUT}/look.png", np.vstack([np.hstack([r["video"][int(k * (len(r["video"]) - 1) / 7)].numpy() for k in range(8)]) for r in random.Random(2).sample(R, min(5, len(R)))])); say("全部おわり")

if __name__ == "__main__": main()
