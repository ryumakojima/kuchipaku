"""more.json から、1人が正面で話していそうな動画を選ぶ → titles2.json"""
import collections, json, re
W = "/tmp/kuchi"; J = json.load(open(f"{W}/more.json", encoding="utf-8")); P = []
for t, (sec, h, lic, who, q) in J.items():
    s = 0
    if re.search("首相官邸|デジタル庁|内閣|防衛省|厚生労働省|外務省|文部科学省|環境省|総務省|経済産業省|農林水産省|国土交通省|消費者庁|庁$|省", who): s += 2
    if re.search("記者会見|大臣会見|長官会見|定例会見|臨時会見|メッセージ|所信|談話|挨拶|あいさつ|講演|演説", t): s += 2
    if re.search("総理大臣記者会見|総理大臣会見", t) and re.search("令和[2-9]", t): s -= 3           # 手話通訳や質問者が映り、使える場面が少ない
    if re.search("プロレス|試合|vs|戦闘|訓練|離陸|着陸|入隊式|音楽|ライブ|踊|祭|走行|電車|鉄道|字幕なし|手話", t + who): s -= 5
    if h < 360: s -= 1
    if s >= 2: P.append((s, t, sec, who))
P.sort(key=lambda x: -x[0]); by = collections.Counter(); out = []
for s, t, sec, who in P:
    k = re.sub(r"[\d０-９年月日（）()令和平成\s.\-－―ー【】「」].*", "", t)[:6]
    if by[k] >= 40: continue
    by[k] += 1; out.append(t)
json.dump(out, open(f"{W}/titles2.json", "w"), ensure_ascii=False, indent=0)
print(len(J), "→", len(P), "→", len(out)); print(by.most_common(40))
