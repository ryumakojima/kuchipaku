"""会見以外の動画から、1人が正面で話している場面を切り出す（CPUだけ。4台で手分け）
切り出し方は takes.py と同じで、動画の選び方だけがちがう"""
import hashlib, json, os, re, subprocess, time
FILES_ = __FILES__; SLOT = "__SLOT__"; R = os.environ.get("REPO", "/tmp/repo")
if not os.path.exists(R): subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/ryumakojima/kuchipaku", R], check=True)
code = open(f"{R}/colab/takes.py", encoding="utf-8").read().replace("__FILES__", "{}", 1).replace("__PARTS__", "4", 1).replace("__PART__", SLOT[-1], 1)
exec(compile(code.rsplit('if __name__ == "__main__"', 1)[0], "takes.py", "exec"), globals())
MOST = 25      # スーツ旅行は本数がとても多いので、1台あたりここまで（1人に偏らせない）
WHO = {"Suit Travel": "", "料理研究家リュウジ": "", "高木 豊": "", "i☆Ris": "^(?!.*(MV|Music|LIVE|ライブ|予告|感謝の気持ち)).*", "デジタル庁": "", "助けあいジャパン": "", "matvlive": "", "Latenscurtis": "", "Wadakuramon": "", "Hindoujin": "", "マイナビニュース": "", "OurPlanet-TV": "",
       "海上自衛隊": "艦Tube|退職自衛官|職場紹介|ワークライフ|カイジ|聞いて|採用|紹介|教育隊|特別編", "首相官邸": "トークルーム|第[0-9０-９]+話|最終話|対談|車座|骨太|お願い|解説", "崇城大学": "教授|TV", "Harada": ""}      # 作者 → 使う題名
EXTRA = ['2021航空業界を目指すあなたへ～高校生のための特別セミナー～.webm', "Sakurai & Harada- A Special Talk - Sakurai Special- Ep. 3 - Harada's Bar.webm", 'Use Cases for Wikidata Author and Book Data.webm', '①鮫島國三講師 漢詩を楽しむ会.webm', '【SOJO TV】２分半でワカル！授業料０円！？特待生制度「ミライク」って？.webm', '堀部典子准教授-崇城大学 情報学部 情報学科.webm', '岩上孝二教授-崇城大学 芸術学部 デザイン学科.webm', '東康二教授-崇城大学 工学部 建築学科.webm', '武谷浩之教授-崇城大学 生物生命学部 応用生命科学科.webm', '長濱一弘教授-崇城大学 生物生命学部 応用微生物工学科.webm']

def chosen():
    """colab/find2.py が作った一覧（all.json）から、会見以外で話している動画を選ぶ"""
    J = json.load(open(max(glob.glob(os.environ.get("INPUT", "/kaggle/input") + "/**/all.json", recursive=True), key=os.path.getmtime), encoding="utf-8")); T = set(EXTRA)
    for t, x in J.items():
        w = next((w for w in WHO if w in x["who"]), None)
        if w and x["kind"] != "会見" and x["sec"] >= 60 and re.search(WHO[w], t) and not re.search("Music Video|shorts|卒業式|表彰式|予告", t, re.I): T.add(t)
    return T, {t for t, x in J.items() if "Suit Travel" in x["who"]}

NO = "Music|MV|音楽|演奏|shorts|卒業式|表彰式|式典|予告|サミット|首脳|訪問|晩餐|歓迎|表敬|視察|飛行|進水|出港|入港|展示|ダイジェスト|アニメ|イラスト|Trailer|LIVE|ライブ"

def rest():
    """2回目（more0〜3）: 1回目に使わなかった、会見以外の動画。役所の人のメッセージなども入れて、話す人を増やす。いろいろな人のものを先に、スーツ旅行は後に"""
    J = json.load(open(max(glob.glob(os.environ.get("INPUT", "/kaggle/input") + "/**/all.json", recursive=True), key=os.path.getmtime), encoding="utf-8")); h = lambda t: int(hashlib.md5(t.encode()).hexdigest(), 16); L, many = chosen(); first = set()
    for p in range(PARTS): T = sorted((t for t in L if h(t) % PARTS == p), key=h); first |= {t for t in T if t not in many} | set([t for t in T if t in many][:MOST])
    ok = [t for t, x in J.items() if t not in first and x["kind"] != "会見" and x["sec"] >= 60 and (x["kind"] == "役所のメッセージなど" or any(w in x["who"] for w in WHO)) and not re.search(NO, t, re.I)]
    T = sorted((t for t in ok if h(t) % PARTS == PART), key=h); return [t for t in T if t not in many] + [t for t in T if t in many]

def titles():
    import requests
    h = lambda t: int(hashlib.md5(t.encode()).hexdigest(), 16); L, many = chosen(); T = sorted((t for t in L if h(t) % PARTS == PART), key=h); T = [t for t in T if t not in many] + [t for t in T if t in many][:MOST]; T = rest() if SLOT.startswith("more") else T; held = set(re.findall(r"v=([\w-]{11})", open(f"{W}/heldout.txt").read())); rows = []; skip = 0
    for i in range(0, len(T), 20):
        q = {"action": "query", "format": "json", "titles": "|".join("File:" + t for t in T[i:i+20]), "prop": "videoinfo|extlinks", "viprop": "url|size|extmetadata", "ellimit": "max"}
        for n in range(7):
            r = requests.post(API, data=q, headers=H, timeout=60)
            if r.status_code == 200 and "query" in r.json(): break
            time.sleep(10 * 2 ** n)
        for p in r.json()["query"]["pages"].values():
            if "videoinfo" not in p: skip += 1; continue
            if held & set(re.findall(r"(?:v=|youtu\.be/)([\w-]{11})", json.dumps(p.get("extlinks", [])))): skip += 1; continue      # 実力を測る動画と同じものは使わない
            v = p["videoinfo"][0]; m = v["extmetadata"]; name = re.sub(r"[^\w\-]+", "_", p["title"][5:].rsplit(".", 1)[0])[:70] + "." + v["url"].split("?")[0].rsplit(".", 1)[1]
            rows.append([name, p["title"], re.sub("<[^>]+>", "", m.get("Artist", {}).get("value", "")).strip(), m.get("LicenseShortName", {}).get("value", ""), v["descriptionurl"], v["url"].split("?")[0]])
    print("一覧", len(T), "/ 使えない", skip, flush=True); o = {t: i for i, t in enumerate(T)}; return sorted(rows, key=(lambda r: o.get(r[1][5:], 9999)) if SLOT.startswith("more") else (lambda r: hashlib.md5(r[0].encode()).hexdigest()))

if __name__ == "__main__": main()
