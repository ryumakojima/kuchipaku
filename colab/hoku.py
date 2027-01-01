"""北海道大学オープンコースウェアの講義のうち、ページに「CC BY-NC」とはっきり書かれたものだけを一覧にする（CPUだけ、動画は落とさない）→ hoku.json
「制限資料」は見るだけの決まりなので使わない。robots.txt で許されている /lecture/ だけを、1秒に2回くらいまでのゆっくりした速さで見る"""
import collections, html, json, os, re, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
FILES = __FILES__; OUT = os.environ.get("OUT", "/kaggle/working"); T0 = time.time(); say = lambda *a: print(f"[{(time.time() - T0) / 60:.0f}分]", *a, flush=True)
H = {"User-Agent": "kuchipaku/1.0 (+https://github.com/ryumakojima/kuchipaku; non-commercial lip-reading research)"}; B = "https://ocw.hokudai.ac.jp"; LOCK = threading.Lock(); LAST = [0.]

def get(u):
    import requests
    for n in range(5):
        with LOCK: w = max(0, LAST[0] + .45 - time.time()); time.sleep(w); LAST[0] = time.time()
        try:
            r = requests.get(u, headers=H, timeout=60)
            if r.status_code == 200: return r.text
            if r.status_code == 404: return ""
        except Exception as e: print("もう一度", str(e)[:80], flush=True)
        time.sleep(10 * 2 ** n)
    return ""

text = lambda h: re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"(?s)<(script|style).*?</\1>", " ", h)))).strip()

def look(u):
    h = get(u)
    if not h: return None
    a = h.find('class="screen"'); b = h.find("<footer"); m = h[a if a > 0 else 0:b if b > 0 else None]; t = text(m); main = m.split("Video List of this lecture")[0]
    ids = list(dict.fromkeys(re.findall(r"entry_id/([01]_[a-z0-9]{8})|entryId[=/]([01]_[a-z0-9]{8})", m))); ids = [x or y for x, y in ids]
    mov = [(text(x)[:120]) for x in re.findall(r"(?s)<li[^>]*>(.*?)</li>", main)][:80]
    return {"url": u, "title": text((re.search(r"(?s)<title>(.*?)</title>", h) or [0, ""])[1]).split(" – ")[0][:200], "cc": bool(re.search(r"CC\s*BY[\s-]*NC|creativecommons\.org/licenses/by-nc/", m, re.I)), "limit": "制限資料" in t, "year": (re.search(r'title_year">\s*(\d{4})', m) or [0, ""])[1], "who": (re.search(r"Instructor\s*[：:]?\s*(.{2,60})", t) or [0, ""])[1], "ids": ids, "movies": mov, "nmov": len(re.findall(r"movie_id[=\"']", m)), "text": t[:600]}

def main():
    subprocess.run(f"{sys.executable} -m pip install -q requests", shell=True); L = []; last = 241
    with ThreadPoolExecutor(4) as ex:
        for i, h in enumerate(ex.map(lambda p: get(f"{B}/lecture" + (f"/page/{p}" if p > 1 else "")), range(1, last + 1))):
            L += [u for u in re.findall(r'href="(https://ocw\.hokudai\.ac\.jp/lecture/[^"/?#]+)/?"', h)]
            if i % 60 == 0: say("一覧", i + 1, "ページ / 講義", len(set(L)))
        L = list(dict.fromkeys(L)); say("講義", len(L)); R = []
        for i, x in enumerate(ex.map(look, L)):
            if x: R.append(x)
            if i == 0: print(json.dumps(x, ensure_ascii=False)[:1500], flush=True)
            if i % 400 == 0: say("見た", i + 1, "/", len(L), "CC BY-NC", sum(r["cc"] for r in R), "制限", sum(r["limit"] for r in R), "どちらの表示もない", sum(not r["cc"] and not r["limit"] for r in R)); json.dump(R, open(f"{OUT}/hoku.json", "w"), ensure_ascii=False)
            if time.time() - T0 > 10 * 3600: say("時間なので、ここまで"); break
    json.dump(R, open(f"{OUT}/hoku.json", "w"), ensure_ascii=False); C = [r for r in R if r["cc"]]
    say("CC BY-NC と書かれた講義", len(C), "/ 動画の番号", len({i for r in C for i in r["ids"]}), "/ 制限と両方", sum(r["limit"] for r in C)); print("  年", sorted(collections.Counter(r["year"] for r in C).items()))
    for r in C[:120]: print(f"講義|{r['year']}|{r['who'][:24]}|動画{len(r['ids'])}|{'制限も' if r['limit'] else ''}|{r['title'][:60]}", flush=True)
    for r in [r for r in R if not r["cc"] and not r["limit"]][:25]: print(f"表示なし|{r['year']}|{r['title'][:50]}|{r['text'][-160:]}", flush=True)
    say("全部おわり")

if __name__ == "__main__": main()
