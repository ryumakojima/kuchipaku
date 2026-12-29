"""文字起こしのうち、日本語でない場面を空にする（一回かぎりの手直し）"""
import glob, json, re
n = 0
for f in glob.glob("/tmp/kuchi/takes/*.asr"):
    t = "".join(w[2] for w in json.load(open(f, encoding="utf-8"))).replace(" ", "")
    if t and len(re.findall("[ぁ-んァ-ヶー一-龠々]", t)) < .6 * len(t): open(f, "w").write("[]"); n += 1
print("日本語でない場面", n)
