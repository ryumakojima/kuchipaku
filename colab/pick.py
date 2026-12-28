"""more.json から、1人が正面で話していそうな動画を選ぶ → titles2.json"""
import collections, json, re
W = "/tmp/kuchi"; J = json.load(open(f"{W}/more.json", encoding="utf-8")); P = []
for t, (sec, h, lic, who, q) in J.items():
    s = 0; pm = re.search("総理", t) and re.search("記者会見|会見", t) and re.search("令和[2-9２-９]|202[0-9]", t)      # 手話通訳や質問者が映り、使える場面が少ない
    if "デジタル庁" in who: s += 3
    if re.search("首相官邸|内閣官房|山田太郎", who): s += 1
    if re.search("ビデオメッセージ|からのメッセージ|メッセージ|教室|談話", t): s += 3
    if re.search("大臣記者会見|大臣会見|長官会見|官房長官|閣僚記者会見|就任会見|定例会見|臨時会見", t) and not pm: s += 3
    if re.search("所信|年頭|スピーチ|講演", t): s += 1
    if pm: s -= 3
    if re.search("プロレス|試合|戦闘|訓練|共同記者|共同会見|首脳|訪問|式典|サミット|会議|歓迎|晩餐|視察|表敬|手話|サイバー|ダイジェスト|[A-Za-z]{12}", t + who): s -= 3
    if h < 360: s -= 1
    if s >= 1: P.append((s, t, sec))
P.sort(key=lambda x: (-x[0], x[1])); by = collections.Counter(); out = []
for s, t, sec in P:                               # 同じ人の定例会見ばかりにならないように
    by[t[:7]] += 1
    if by[t[:7]] <= 12: out.append(t)
json.dump(out, open(f"{W}/titles2.json", "w"), ensure_ascii=False, indent=0)
print(len(J), "→", len(P), "→", len(out)); print(" / ".join(t.rsplit(".", 1)[0][:26] for t in out))
