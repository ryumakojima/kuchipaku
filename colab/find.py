"""Wikimedia Commonsの日本語動画を、会見とそれ以外に分けて数える（CPUだけ、学習なし、動画は落とさない）
1. すでに切り出してある場面の内訳  2. まだ使っていない動画のうち、会見以外で1人が話していそうなもの → find.json"""
import collections, glob, json, os, re, subprocess, sys, time
FILES = __FILES__
INPUT = os.environ.get("INPUT", "/kaggle/input"); OUT = os.environ.get("OUT", "/kaggle/working"); T0 = time.time(); say = lambda *a: print(f"[{(time.time() - T0) / 60:.0f}分]", *a, flush=True)
A = "https://commons.wikimedia.org/w/api.php"; H = {"User-Agent": "kuchipaku/1.0 (https://github.com/ryumakojima/kuchipaku) python-requests"}
STOCK = re.compile("と思い|と考えて|いただ|ございま|というふうに|していき|ております|お願い")      # 会見でよく出る決まり文句
PRESS = re.compile("会見|閣僚|内閣|官房|所信|年頭|談話|施政|答弁|国会|委員会|政見|候補|記者|ぶら下がり|会合|答申|本部")
FORMAL = re.compile("大臣|総理|首相|長官|知事|市長|町長|議員|副大臣|政務官|党|メッセージ|挨拶|あいさつ|式辞|演説|祝辞|省|庁")
TALK = re.compile("インタビュー|講演|講義|講座|教室|対談|対話|座談|解説|説明|トーク|語る|語り|話|体験|証言|紹介|自己紹介|スピーチ|朗読|落語|授業|セミナー|方言|日本語|レビュー|やってみ|作り方|使い方|vlog|ブログ|日記|ニュース|選手|作家|監督|教授|先生|社長|さん", re.I)
NG = re.compile("プロレス|試合|戦闘|訓練|首脳|訪問|式典|サミット|歓迎|晩餐|視察|表敬|ダイジェスト|中国新|巴士|HoneyWorks|バス|列車|電車|駅|鉄道|踏切|発車|走行|放送事故|花火|祭|踊|ダンス|ライブ|演奏|歌|アニメ|ゲーム|手話|空撮|噴火|地震|台風")
def kind(t): return "会見" if PRESS.search(t) else "役所のメッセージなど" if FORMAL.search(t) else "それ以外"
def name_of(t, ext): return re.sub(r"[^\w\-]+", "_", t.rsplit(".", 1)[0])[:70] + "." + ext      # 切り出しのとき（takes.py）と同じ名前の付け方

def ask(k):
    import requests
    for n in range(7):
        try:
            r = requests.post(A, data={"action": "query", "format": "json", "formatversion": 2, **k}, headers=H, timeout=60)
            if r.status_code == 200:
                j = r.json()
                if "error" not in j: return j
                if "busy" not in j["error"].get("info", ""): say("だめ:", str(k.get("gsrsearch"))[:60], j["error"].get("info", "")[:120]); return {}
        except Exception as e: print("もう一度:", str(e)[:80], flush=True)
        time.sleep(5 * 2 ** n)
    return {}

INFO = {"prop": "videoinfo", "viprop": "extmetadata|size|url", "viextmetadatafilter": "LicenseShortName|Artist|ImageDescription|Categories"}
plain = lambda x: re.sub(r"\s+", " ", re.sub("<[^>]+>", " ", x or "")).strip()
def take(found, r, q):
    for p in r.get("query", {}).get("pages", []):
        v = (p.get("videoinfo") or [{}])[0]; m = v.get("extmetadata", {}); g = lambda n: plain(str(m.get(n, {}).get("value", "")))
        if v.get("duration"): found.setdefault(p["title"][5:], {"sec": round(v["duration"]), "h": v.get("height", 0), "lic": g("LicenseShortName"), "who": g("Artist")[:40], "desc": g("ImageDescription")[:300], "cats": g("Categories")[:400], "ext": v.get("url", "x.webm").split("?")[0].rsplit(".", 1)[-1], "q": q})

def search(found, q, most=6000):
    off = n = 0
    while off is not None and off < most:
        r = ask({"generator": "search", "gsrnamespace": 6, "gsrsearch": q, "gsrlimit": 50, "gsroffset": off, **INFO}); n += len(r.get("query", {}).get("pages", [])); take(found, r, q); off = r.get("continue", {}).get("gsroffset"); time.sleep(2)
    return n

def have():
    """すでに切り出してある場面 → 使った動画の名前"""
    import torch
    L = [c for f in glob.glob(f"{INPUT}/**/long.pt", recursive=True)[:1] for c in torch.load(f, weights_only=False)]; by = collections.defaultdict(lambda: [0, 0, 0]); src = collections.defaultdict(float)
    for c in L:
        if c["src"].startswith("http"): continue
        s = len(c["feats"][0]) / 25; b = by[kind(c["src"])]; b[0] += s; b[1] += 1; b[2] += bool(STOCK.search(c["text"])); src[c["src"]] += s
    for g, (s, n, w) in sorted(by.items()): say(f"いまのデータ {g}: {s / 60:.0f}分 / {n} 文 / 動画 {sum(kind(x) == g for x in src)} 本 / 決まり文句を含む文 {100 * w / n:.0f}%")
    for x, s in sorted(((x, s) for x, s in src.items() if kind(x) != "会見"), key=lambda z: -z[1])[:60]: print(f"   {kind(x)} {s / 60:.1f}分 {x[:70]}", flush=True)
    return set(src)

def main():
    if not os.environ.get("NOSETUP"): subprocess.run(f"{sys.executable} -m pip install -q requests", shell=True)
    used = have(); found = {}
    Q = ['haswbstatement:P407=Q5287', 'incategory:"Videos in Japanese"', 'deepcat:"Videos in Japanese"', 'deepcat:"Japanese-language videos"', 'deepcat:"Interviews in Japanese"', 'deepcat:"Videos of people speaking Japanese"', 'deepcat:"WIKITONGUES videos in Japanese"', 'Wikitongues Japanese', 'speaking Japanese', 'Japanese interview', 'Japanese lecture']
    Q += ["インタビュー", "講演", "講義", "対談", "対話", "解説", "説明", "トーク", "語る", "体験談", "証言", "自己紹介", "スピーチ", "朗読", "落語", "授業", "セミナー", "方言", "レビュー", "作り方", "使い方", "選手 コメント", "作家", "監督 インタビュー", "教授", "先生", "学生", "社長", "ニュース 解説", "ウィキペディア", "ウィキメディア", "動画 話", "こんにちは", "日記", "紹介"]
    for q in Q: n = search(found, f"{q} filetype:video"); say(q, n, "本 / 合計", len(found))
    ja = {}
    for t, x in found.items():
        x["kind"] = kind(t); jp = bool(re.search("[ぁ-んァ-ン]", t + x["desc"])) or bool(re.search("Japanese|日本語", t + x["cats"]))
        if jp and 30 <= x["sec"] < 9000 and x["h"] >= 360 and re.match("CC BY|CC0|Public|CC-BY|Attribution|PDM", x["lic"]) and name_of(t, x["ext"]) not in used: ja[t] = x
    h = lambda xs: f"{len(xs)} 本 {sum(x['sec'] for x in xs) / 3600:.1f} 時間"
    for g in ("会見", "役所のメッセージなど", "それ以外"): say(f"まだ使っていない {g}:", h([x for x in ja.values() if x["kind"] == g]))
    good = {t: x for t, x in ja.items() if x["kind"] == "それ以外" and not NG.search(t) and (TALK.search(t + x["desc"]) or re.search("Interview|Lecture|speaking|Wikitongues", t + x["cats"], re.I))}
    say("候補（会見以外で、話していそう）:", h(list(good.values()))); print("   作者:", collections.Counter(x["who"] for x in good.values()).most_common(20), flush=True)
    json.dump(good, open(f"{OUT}/find.json", "w"), ensure_ascii=False)
    for t, x in sorted(good.items(), key=lambda z: (z[1]["who"], z[0])): print(f"候補|{x['sec'] / 60:.0f}|{x['who'][:12]}|{t}", flush=True)
    rest = {t: x for t, x in ja.items() if x["kind"] == "それ以外" and t not in good}
    for w, n in collections.Counter(x["who"] for x in rest.values()).most_common(60): q = [t for t, x in rest.items() if x["who"] == w]; print(f"外|{n}本 {sum(rest[t]['sec'] for t in q) / 60:.0f}分|{w}|" + " / ".join(t[:40] for t in q[:4]), flush=True)
    json.dump(ja, open(f"{OUT}/all.json", "w"), ensure_ascii=False); say("全部おわり")

if __name__ == "__main__": main()
