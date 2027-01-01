"""Internet Archive の日本語の動画のうち、非商用なら使える CC ライセンスのもの（改変禁止 ND は除く）を数える。CPUだけ、動画は落とさない → ia.json"""
import collections, json, os, re, subprocess, sys, time
FILES = __FILES__; OUT = os.environ.get("OUT", "/kaggle/working"); T0 = time.time(); say = lambda *a: print(f"[{(time.time() - T0) / 60:.0f}分]", *a, flush=True)
H = {"User-Agent": "kuchipaku/1.0 (https://github.com/ryumakojima/kuchipaku) research"}; F = "identifier,title,creator,licenseurl,language,runtime,collection,description,subject,date,item_size"
one = lambda x: " / ".join(map(str, x)) if isinstance(x, list) else str(x or "")

def scrape(q, most=20000):
    import requests
    out, cur = [], None
    while len(out) < most:
        for n in range(6):
            try:
                r = requests.get("https://archive.org/services/search/v1/scrape", params={"q": q, "fields": F, "count": 5000, **({"cursor": cur} if cur else {})}, headers=H, timeout=120)
                if r.status_code == 200: break
            except Exception as e: print("もう一度", str(e)[:80], flush=True)
            time.sleep(5 * 2 ** n)
        j = r.json(); out += j.get("items", []); cur = j.get("cursor")
        if not cur: break
    return out

def sec(t):
    t = one(t).split(" / ")[0]; m = re.match(r"^(?:(\d+):)?(\d+):(\d+)", t)
    if m: return int(m[1] or 0) * 3600 + int(m[2]) * 60 + int(m[3])
    m = re.match(r"^([\d.]+)\s*(h|m|s)?", t); return int(float(m[1]) * {"h": 3600, "m": 60}.get(m[2], 1)) if m else 0

def main():
    D = {}
    for q in ("mediatype:movies AND licenseurl:*creativecommons* AND (language:jpn OR language:Japanese OR language:ja OR language:日本語)", "mediatype:movies AND licenseurl:*creativecommons* AND (日本語 OR 講演 OR 講義 OR インタビュー OR 授業 OR 対談 OR 解説)", "mediatype:movies AND licenseurl:*creativecommons* AND (大学 OR 勉強会 OR 研究会 OR セミナー OR 自己紹介 OR 朗読 OR トーク)"):
        r = scrape(q); n = len(D); [D.setdefault(x["identifier"], x) for x in r]; say(len(r), "本 / 新しく", len(D) - n, "|", q[60:130])
    J = {}
    for i, x in D.items():
        l = one(x.get("licenseurl")); t = " ".join(one(x.get(k)) for k in ("title", "creator", "description", "subject"))
        if "-nd" in l or not re.search("[ぁ-んァ-ン]", t): continue
        J[i] = {"title": one(x.get("title"))[:150], "who": one(x.get("creator"))[:60], "lic": "/".join(l.rstrip("/").split("/")[-2:]), "sec": sec(x.get("runtime")), "col": one(x.get("collection"))[:120], "desc": re.sub("<[^>]+>", " ", one(x.get("description")))[:300], "sub": one(x.get("subject"))[:150], "date": one(x.get("date"))[:10], "size": x.get("item_size", 0)}
    say("日本語で、非商用なら使えるもの", len(J), "本 / 長さが分かるもの", f"{sum(x['sec'] for x in J.values()) / 3600:.0f}時間"); print("  ライセンス", collections.Counter(x["lic"] for x in J.values()).most_common(12)); by = collections.defaultdict(list); [by[x["who"] or "（作者なし）"].append(x) for x in J.values()]
    for w, xs in sorted(by.items(), key=lambda z: -len(z[1]))[:110]: print(f"作者|{len(xs)}本 {sum(x['sec'] for x in xs) / 60:.0f}分|{w[:40]}|{xs[0]['lic']}|{xs[0]['col'][:40]}|" + " / ".join(x["title"][:38] for x in xs[:4]), flush=True)
    json.dump(J, open(f"{OUT}/ia.json", "w"), ensure_ascii=False); say("全部おわり")

if __name__ == "__main__":
    subprocess.run(f"{sys.executable} -m pip install -q requests", shell=True); main()
