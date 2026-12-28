"""Wikimedia Commonsから、日本語で1人が話していそうな動画をさらに探す → titles2.json"""
import collections, json, re, requests, sys, time
A = "https://commons.wikimedia.org/w/api.php"; H = {"User-Agent": "kuchipaku/1.0 (https://github.com/ryumakojima/kuchipaku) python-requests"}
import os; W = os.environ.get("KUCHI", "/tmp/kuchi"); old = set(json.load(open(f"{W}/titles.json", encoding="utf-8"))); found = {}
def ask(k):
    for n in range(6):                                 # 混んでいるときは、待ってからもう一度
        try:
            r = requests.post(A, data=k, headers=H, timeout=60)
            if r.status_code == 200: return r.json()
        except Exception as e: print("もう一度:", str(e)[:80])
        time.sleep(5 * 2 ** n)
    raise SystemExit("Commonsにつながりません")
for q in ("大臣記者会見", "閣僚記者会見", "大臣会見", "官房長官 会見", "ビデオメッセージ", "大臣 メッセージ", "知事 会見", "知事 メッセージ", "市長 会見", "市長 メッセージ", "長官 会見", "副大臣", "所信表明", "挨拶 動画", "講演", "インタビュー", "解説", "スピーチ", "政見", "候補", "選手 会見", "社長", "教授"):
    off = 0
    while off is not None and off < 500:
        r = ask({"action": "query", "format": "json", "generator": "search", "gsrnamespace": 6, "gsrsearch": f"{q} filetype:video", "gsrlimit": 50, "gsroffset": off, "prop": "videoinfo", "viprop": "extmetadata|size", "viextmetadatafilter": "LicenseShortName|Artist"})
        for p in r.get("query", {}).get("pages", {}).values():
            v = p.get("videoinfo", [{}])[0]; t = p["title"][5:]; m = v.get("extmetadata", {})
            found[t] = (v.get("duration", 0), v.get("height", 0), m.get("LicenseShortName", {}).get("value", ""), re.sub("<[^>]+>", "", m.get("Artist", {}).get("value", ""))[:24], q)
        off = r.get("continue", {}).get("gsroffset"); time.sleep(.3)
def get(**k):
    k = {"action": "query", "format": "json", **k}
    while True:
        r = ask(k); yield r
        if "continue" not in r: return
        k.update(r["continue"]); time.sleep(.2)
cats = collections.Counter(); T = list(old)                      # 使った動画と同じ分類に入っている動画も集める
for i in range(0, len(T), 40):
    for r in get(prop="categories", titles="|".join("File:" + t for t in T[i:i+40]), cllimit="max"):
        for p in r["query"]["pages"].values(): cats.update(c["title"] for c in p.get("categories", []))
names = set()
for c, n in cats.most_common(400):
    if re.search("CC-BY|CC-PD|License|review|Uploaded|WebM|webm|maintenance|Self-pub|template|needing|without", c): continue
    k = 0; size = max(x.get("categoryinfo", {}).get("files", 0) for r in get(prop="categoryinfo", titles=c) for x in r["query"]["pages"].values())
    if size > 2500 or not re.search("[ぁ-んァ-ン一-龥]|[Jj]apan|Prime Minister|minister|conference|Agency|[Vv]ideo", c): print("  -", n, size, c); continue
    for r in get(list="categorymembers", cmtitle=c, cmtype="file", cmlimit=500):
        for m in r["query"]["categorymembers"]:
            if re.search(r"\.(webm|ogv|mp4)$", m["title"]): names.add(m["title"][5:]); k += 1
    if k > 5: print(n, k, c)
names = sorted(t for t in names - set(found) - old if re.search("[ぁ-んァ-ン一-龥]", t))
for i in range(0, len(names), 40):
    for p in ask({"action": "query", "format": "json", "titles": "|".join("File:" + t for t in names[i:i+40]), "prop": "videoinfo", "viprop": "extmetadata|size", "viextmetadatafilter": "LicenseShortName|Artist"})["query"]["pages"].values():
        v = p.get("videoinfo", [{}])[0]; m = v.get("extmetadata", {})
        found[p["title"][5:]] = (v.get("duration", 0), v.get("height", 0), m.get("LicenseShortName", {}).get("value", ""), re.sub("<[^>]+>", "", m.get("Artist", {}).get("value", ""))[:24], "cat")
ja = {t: x for t, x in found.items() if t not in old and re.search("[ぁ-んァ-ン一-龥]", t) and 40 < x[0] < 9000 and x[1] >= 240 and re.match("CC BY|CC0|Public|CC-BY|Attribution", x[2])}
json.dump(ja, open(f"{W}/more.json", "w"), ensure_ascii=False)
print(len(found), len(ja), round(sum(x[0] for x in ja.values()) / 3600, 1), "h"); print(collections.Counter(x[3] for x in ja.values()).most_common(25))
