"""会見以外の動画（colab/talk.json の一覧）から、1人が正面で話している場面を切り出す（CPUだけ。4台で手分け）
切り出し方は takes.py と同じで、動画の選び方だけがちがう"""
import hashlib, json, os, re, subprocess, time
FILES_ = __FILES__; SLOT = "__SLOT__"; R = os.environ.get("REPO", "/tmp/repo")
if not os.path.exists(R): subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/ryumakojima/kuchipaku", R], check=True)
code = open(f"{R}/colab/takes.py", encoding="utf-8").read().replace("__FILES__", "{}", 1).replace("__PARTS__", "4", 1).replace("__PART__", SLOT[-1], 1)
exec(compile(code.rsplit('if __name__ == "__main__"', 1)[0], "takes.py", "exec"), globals())
LIST = json.load(open(f"{R}/colab/talk.json", encoding="utf-8"))

def titles():
    import requests
    T = sorted(t for t in LIST if int(hashlib.md5(t.encode()).hexdigest(), 16) % PARTS == PART); held = set(re.findall(r"v=([\w-]{11})", open(f"{W}/heldout.txt").read())); rows = []; skip = 0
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
    print("一覧", len(T), "/ 使えない", skip, flush=True); return sorted(rows, key=lambda r: hashlib.md5(r[0].encode()).hexdigest())

if __name__ == "__main__": main()
