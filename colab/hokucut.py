"""北海道大学オープンコースウェアの講義（ページに CC BY-NC とはっきり書かれたものだけ）から、先生がカメラに向かって話している場面を切り出す（CPUだけ。4台で手分け）
切り出し方は takes.py と同じ。話す人を増やすのが目的なので、1人16分まで。「制限資料」という言葉があるページは使わない"""
import hashlib, html, json, os, re, subprocess, time
FILES_ = __FILES__; SLOT = "__SLOT__"; R = os.environ.get("REPO", "/tmp/repo")
if not os.path.exists(R): subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/ryumakojima/kuchipaku", R], check=True)
code = open(f"{R}/colab/takes.py", encoding="utf-8").read().replace("__FILES__", "{}", 1).replace("__PARTS__", "4", 1).replace("__PART__", SLOT[-1], 1)
assert code.count("F[0][2] * k < 64") == 1; code = code.replace("F[0][2] * k < 64", "F[0][2] * k < 44")      # 画面のすみに映っているので、顔が少し小さい
exec(compile(code.rsplit('if __name__ == "__main__"', 1)[0], "takes.py", "exec"), globals())
EACH, MOST, CDN = 16 * 60, 4, "https://cdnapisec.kaltura.com/p/2144151/sp/214415100/playManifest/entryId"      # 1人あたりの秒数・本数
H = {"User-Agent": "kuchipaku/1.0 (+https://github.com/ryumakojima/kuchipaku; non-commercial lip-reading research)"}; QUOTA = {}; cut_ = process
text = lambda h: re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"(?s)<(script|style).*?</\1>", " ", h)))).strip()

def process(job):
    global PER
    PER = QUOTA.get(job[1], EACH); return cut_(job)

def videos(h):
    """ページの中の、その講義の動画だけ（おすすめ欄は入れない） → [(番号, 話している人, 秒)]"""
    a = h.split("popular_posts")[0]; ids = list(dict.fromkeys(re.findall(r"[^a-z0-9_]([01]_[a-z0-9]{8})(?![a-z0-9])", a))); t = text(a); out = []
    main = (re.search(r"教員\s*(.{2,20}?)\s*[（(]", t) or [0, ""])[1]
    for n, i in enumerate(ids):
        p = a.find(i); q = min([a.find(j) for j in ids if a.find(j) > p] or [len(a)]); b = a[p:q]; d = re.search(r'duration" content="(\d+)', b); w = re.search(r"min\.\s*(.{2,20}?)\s*[（(]", text("<i " + b))
        out.append((i, re.sub(r"\s", "", w[1] if w else main) or "?", int(d[1]) if d else 0))
    return out

def titles():
    import requests
    J = json.load(open(max(glob.glob(os.environ.get("INPUT", "/kaggle/input") + "/**/hoku.json", recursive=True), key=os.path.getmtime), encoding="utf-8")); V = {}
    for x in J:
        if not x["cc"] or x["limit"] or x["url"].endswith("/feed"): continue
        for n in range(4):
            r = requests.get(x["url"], headers=H, timeout=60); time.sleep(1.2)
            if r.status_code == 200: break
            time.sleep(20 * 2 ** n)
        h = r.text
        if r.status_code != 200 or "制限資料" in h.split("popular_posts")[0] or not re.search(r"CC\s*BY[\s-]*NC|licenses/by-nc/", h.split("<footer")[0], re.I): print("使わない", x["url"], r.status_code); continue
        for i, w, s in videos(h):
            if s >= 60 or not s: V.setdefault(w if w != "?" else x["url"], []).append((i, w, s, x))
    print("話す人", len(V), {w[-12:]: f"{len(v)}本{sum(y[2] for y in v) // 60}分" for w, v in V.items()}, flush=True); rows = []; h = lambda t: int(hashlib.md5(t.encode()).hexdigest(), 16)
    for p, w in enumerate(sorted(V, key=h)):
        if p % PARTS != PART: continue
        v = V[w]; v = v if len(v) <= MOST else [v[round(k * (len(v) - 1) / (MOST - 1))] for k in range(MOST)]
        for i, who, s, x in v: QUOTA[i + ".mp4"] = EACH / len(v); rows.append([i + ".mp4", x["title"], f"北大OCW {who}", "CC BY-NC", x["url"], f"{CDN}/{i}/format/applehttp/protocol/https/a.m3u8"])
    return rows

def fetch(r):
    """いちばん大きい画面の映像を、初めの30分だけ"""
    import requests
    f = f"{IN}/{r[0]}"
    for n in range(3):
        try:
            t = requests.get(r[5], headers=H, timeout=60).text; L = [(int(w), u.strip()) for w, u in re.findall(r"#EXT-X-STREAM-INF:[^\n]*?RESOLUTION=(\d+)x\d+[^\n]*\n(https?://[^\n]+)", t)]; assert L, t[:80]
            c = subprocess.run(["ffmpeg", "-y", "-v", "error", "-user_agent", H["User-Agent"], "-i", max(L)[1], "-t", "1800", "-c", "copy", "-bsf:a", "aac_adtstoasc", f], capture_output=True, text=True)
            if os.path.exists(f) and os.path.getsize(f) > 1e6: print("  落とした", r[0], max(L)[0], f"{os.path.getsize(f) / 1e6:.0f}MB", r[2], flush=True); return f
            err = c.stderr[-150:]
        except Exception as e: err = str(e)[:120]
        time.sleep(15 * 2 ** n)
    print("落とせない:", r[0], err, flush=True)

if __name__ == "__main__": main()
