"""Wikimedia Commonsから、日本語で1人が話していそうな動画をさらに探す → titles2.json"""
import collections, json, re, requests, sys, time
A = "https://commons.wikimedia.org/w/api.php"; H = {"User-Agent": "kuchipaku/1.0 (https://github.com/ryumakojima/kuchipaku) python-requests"}
W = "/tmp/kuchi"; old = set(json.load(open(f"{W}/titles.json", encoding="utf-8"))); found = {}
for q in ("大臣記者会見", "閣僚記者会見", "大臣会見", "官房長官 会見", "ビデオメッセージ", "大臣 メッセージ", "知事 会見", "知事 メッセージ", "市長 会見", "市長 メッセージ", "長官 会見", "副大臣", "所信表明", "挨拶 動画", "講演", "インタビュー", "解説", "スピーチ", "政見", "候補", "選手 会見", "社長", "教授"):
    off = 0
    while off is not None and off < 500:
        r = requests.get(A, params={"action": "query", "format": "json", "generator": "search", "gsrnamespace": 6, "gsrsearch": f"{q} filetype:video", "gsrlimit": 50, "gsroffset": off, "prop": "videoinfo", "viprop": "extmetadata|size", "viextmetadatafilter": "LicenseShortName|Artist"}, headers=H, timeout=60).json()
        for p in r.get("query", {}).get("pages", {}).values():
            v = p.get("videoinfo", [{}])[0]; t = p["title"][5:]; m = v.get("extmetadata", {})
            found[t] = (v.get("duration", 0), v.get("height", 0), m.get("LicenseShortName", {}).get("value", ""), re.sub("<[^>]+>", "", m.get("Artist", {}).get("value", ""))[:24], q)
        off = r.get("continue", {}).get("gsroffset"); time.sleep(.3)
ja = {t: x for t, x in found.items() if t not in old and re.search("[ぁ-んァ-ン一-龥]", t) and 40 < x[0] < 9000 and x[1] >= 240 and re.match("CC BY|CC0|Public|CC-BY|Attribution", x[2])}
json.dump(ja, open(f"{W}/more.json", "w"), ensure_ascii=False)
print(len(found), len(ja), round(sum(x[0] for x in ja.values()) / 3600, 1), "h"); print(collections.Counter(x[3] for x in ja.values()).most_common(25))
