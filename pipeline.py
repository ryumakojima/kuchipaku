"""口パク学習の自動運転。GitHub Actionsから定期的に呼ばれ、毎回つぎの一手だけ進める。

Kaggleで実行中 → 何もしない ／ 終わった → 結果を保存して、続きか次の量を実行 ／ 止まった → 3回までやり直す
「集める」（CPU。待ち時間も無料枠の消費もない）→「学習」（GPU）を1組として、動画の量を増やしながら繰り返す。
2つのノート c と d を交互に使い、つねに「最後に成功したほう」の出力から続ける。
最初に元モデルを、その後は学習が1回終わるたびに、kuchipaku-web がモデルをブラウザ用に変換し、web.yml がページに載せる。
"""
import json, os, re, subprocess, tempfile, time
from pathlib import Path

USER = os.environ.get("KAGGLE_USER", "ryumakojima")
TARGETS = [60, 180, 360]          # 集める動画の長さ（分）。順に増やす
ROOT = Path(__file__).parent
STATE, RESULTS = ROOT / "state.json", ROOT / "results"
WAIT = re.compile(r"too new|try again later|quota|maximum .*session|limit|429|50[0234]", re.I)   # 待てば直るもの


def kaggle(*a):
    p = subprocess.run(["kaggle", "kernels", *a], capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr).strip()


def tidy(out):
    """ログから文字化けと、いらない行を除く"""
    try: out = "".join(e.get("data", "") for e in json.loads(out)) if out.lstrip().startswith("[{") else out
    except ValueError: pass
    if "ã" in out:
        try: out = "".join(c if ord(c) < 256 else "?" for c in out).encode("latin-1").decode("utf-8", "replace")
        except UnicodeError: pass
    lines = [l.rstrip()[:300] for l in re.split(r"[\r\n]+", out)]
    return "\n".join(l for l in lines if l.strip() and not re.search(r"\.{5,}|\d+%\s*\[|frozen[ _]modules|PYDEVD_|SyntaxWarning|^W0000|^I0000|NbConvertApp|^INFO: \[|LiteRT|litert", l))


def peek(name, seconds=60, to="now.txt"):
    """実行中のログを少しだけ読み、終わりのほうを results/ に残す"""
    try:
        out = subprocess.run(["kaggle", "kernels", "logs", name, "--follow"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             timeout=seconds, env={**os.environ, "PYTHONUNBUFFERED": "1"}).stdout
    except subprocess.TimeoutExpired as e: out = e.stdout or b""
    lines = tidy(out.decode("utf-8", "replace")).splitlines()[-60:]
    RESULTS.mkdir(exist_ok=True); (RESULTS / to).write_text("\n".join(l[:300] for l in lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def notify(title, body):
    print(f"★ {title}\n{body}")
    if os.environ.get("GH_TOKEN"):
        subprocess.run(["gh", "issue", "create", "--title", title, "--body", body], check=False)


def save(s):
    STATE.write_text(json.dumps(s, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def source(s):
    """続きに使うもの。ふだんは前のノートの出力、Colabで学習したときはそこから戻したデータ"""
    colab = s["good"] == "colab"
    return {"kernel_sources": [] if colab or not s["good"] else [f"{USER}/kuchipaku-{s['good']}"],
            "dataset_sources": [f"{USER}/kuchipaku-colab"] if colab else []}


def push(s):
    """つぎの実行をKaggleに送る。画面もスマホもいらない"""
    if s.get("extra"): return push_extra(s)
    if s["phase"] == "collect" and time.time() < s.get("wait", 0): return print("休止中。次に集めるのは", time.strftime("%m/%d %H:%M UTC", time.gmtime(s["wait"])))
    slot = "d" if s["good"] == "c" else "c"
    target, gpu = TARGETS[s["level"]], s["phase"] == "train"
    with tempfile.TemporaryDirectory() as d:
        nb = (ROOT / "notebook.ipynb").read_text(encoding="utf-8")
        assert nb.count("TARGET_MINUTES = 60 ") == 1 and nb.count('MODE = \\"全部\\" ') == 1
        nb = nb.replace("TARGET_MINUTES = 60 ", f"TARGET_MINUTES = {target} ").replace('MODE = \\"全部\\" ', f'MODE = \\"{"学習だけ" if gpu else "収集だけ"}\\" ')
        Path(d, "notebook.ipynb").write_text(nb, encoding="utf-8")
        Path(d, "kernel-metadata.json").write_text(json.dumps({
            "id": f"{USER}/kuchipaku-{slot}", "title": f"kuchipaku-{slot}", "code_file": "notebook.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": gpu,
            "enable_internet": True, **({"machine_shape": "NvidiaTeslaT4"} if gpu else {}), "competition_sources": [], "model_sources": [], **source(s)}))
        code, out = kaggle("push", "-p", d)
    print(out)
    if code == 0 and "successfully pushed" in out:
        if "not valid kernel sources" in out: print("前回の出力をつなげられなかったので、最初からになります")
        s["running"] = slot
        print(f"kuchipaku-{slot} で{'学習' if gpu else '動画集め'}を開始（目標 {target}分）")
    elif WAIT.search(out):
        print("Kaggle側の制限で待ち。次の回でもう一度送ります")
    else:
        fail(s, "Kaggleに送れませんでした", out)


PARTS = 4
def takes(s):
    """長い会見から話している場面を切り出す仕事を、CPUだけの4台で手分けする。全部そろったら、GPUの学習（colab/long.py）に進む"""
    t, C = s["takes"], ROOT / "colab"
    for i in list(t["todo"]):
        code = (C / "takes.py").read_text(encoding="utf-8").replace("__FILES__", repr({n: (C / n).read_text(encoding="utf-8") for n in ("titles.json", "more.py")}), 1).replace("__PARTS__", str(PARTS), 1).replace("__PART__", str(i), 1)
        with tempfile.TemporaryDirectory() as d:
            Path(d, "run.py").write_text(code, encoding="utf-8")
            Path(d, "kernel-metadata.json").write_text(json.dumps({
                "id": f"{USER}/kuchipaku-t{i}", "title": f"kuchipaku-t{i}", "code_file": "run.py", "language": "python", "kernel_type": "script",
                "is_private": True, "enable_gpu": False, "enable_internet": True, "competition_sources": [], "model_sources": [], **source(s)}))
            c, out = kaggle("push", "-p", d)
        print(out)
        if c == 0 and "successfully pushed" in out: t["todo"].remove(i); t["run"].append(i)
        elif WAIT.search(out): break
        else: RESULTS.mkdir(exist_ok=True); (RESULTS / "takes_error.txt").write_text(out + "\n", encoding="utf-8"); break
    else:
        for i in list(t["run"]):
            c, out = kaggle("status", f"{USER}/kuchipaku-t{i}"); print(out); u = out.upper()
            if c: continue
            if "COMPLETE" in u: t["run"].remove(i); t["done"].append(i)
            elif re.search("ERROR|CANCEL_ACK|CANCELLED", u):
                t["run"].remove(i); t["bad"].append(i); RESULTS.mkdir(exist_ok=True)
                (RESULTS / "takes_error.txt").write_text(tidy(kaggle("logs", f"{USER}/kuchipaku-t{i}")[1])[-6000:] + "\n", encoding="utf-8")
            else: peek(f"{USER}/kuchipaku-t{i}", 20)
        if not t["run"] and t["done"] and s["running"] in (None, "m") and s.get("extra") in (None, "m"):      # m（会見1本4分までの学習）は、こちらに含まれるので待たない
            s.update(running=None, extra="n", takes=None, sources=t["done"])


def lab(s, key="lab"):
    """学習とは別の小さな試験（colab/lm.py など）を、CPUだけのKaggleで動かす。結果は results/lab_名前.txt"""
    t, C, name = s[key], ROOT / "colab", f"{USER}/kuchipaku-{key}"
    if any(s.get(k) for k in t.get("after", [])): return print(key, "は、ほかの仕事が終わるのを待っています")
    if not t.get("run"):
        code = (C / f"{t['name']}.py").read_text(encoding="utf-8").replace("__FILES__", repr({"kuchipaku.py": (C / "kuchipaku.py").read_text(encoding="utf-8"), "longlib.py": (C / "long.py").read_text(encoding="utf-8").replace("__FILES__", "{}", 1)}), 1).replace("__SLOT__", key, 1); src = source(s); src["kernel_sources"] = src["kernel_sources"] + t.get("from", []); src["dataset_sources"] = src["dataset_sources"] + t.get("data", [])
        with tempfile.TemporaryDirectory() as d:
            Path(d, "run.py").write_text(code, encoding="utf-8")
            Path(d, "kernel-metadata.json").write_text(json.dumps({"id": name, "title": f"kuchipaku-{key}", "code_file": "run.py", "language": "python", "kernel_type": "script",
                "is_private": True, "enable_gpu": bool(t.get("gpu")), "enable_internet": True, **({"machine_shape": "NvidiaTeslaT4"} if t.get("gpu") else {}), "competition_sources": [], "model_sources": [], **src}))
            c, out = kaggle("push", "-p", d)
        print(out)
        if c == 0 and "successfully pushed" in out: t["run"] = True
        elif not WAIT.search(out): s[key] = None
        return
    c, out = kaggle("status", name); print(out)
    if c == 0 and "RUNNING" in out.upper(): return peek(name, 25, f"lab_{key if t['name'] in ('talk', 'hear', 'hokucut') or key in ('choose', 'choose2', 'choose3', 'mouth2', 'mouth3', 'mouth4', 'big2', 'bigweb4') else t['name']}.txt")
    if c or not re.search("COMPLETE|ERROR|CANCEL", out.upper()): return
    s[key] = None; RESULTS.mkdir(exist_ok=True); (RESULTS / f"lab_{key if t['name'] in ('talk', 'hear', 'hokucut') or key in ('choose', 'choose2', 'choose3', 'mouth2', 'mouth3', 'mouth4', 'big2', 'bigweb4') else t['name']}.txt").write_text(tidy(kaggle("logs", name)[1])[-60000:] + "\n", encoding="utf-8")


def push_extra(s):
    """YouTube以外の動画（colab/kaggle.py）で学習する。終わったら、ふだんの流れに戻る"""
    C = ROOT / "colab"
    # p = 一覧から選ぶのが当たるように、読み取り部分を学習し直す（choice.py）
    long = s["extra"] in ("n", "e", "v", "w", "p")                     # n = 切り出し（takes）の結果を使う学習、e = 顔の切り出し、v = e を使って目（VTP）から学習し直し。それ以外は kaggle.py
    use = ("kuchipaku.py",) if s["extra"] == "n" else ("kuchipaku.py", "choice.py", "phrases.txt") if s["extra"] == "p" else ("kuchipaku.py", "long.py", "vis.py") if long else ("collect.py", "kuchipaku.py", "titles.json", "more.py", "pick.py")
    code = (C / {"n": "long.py", "e": "vis.py", "v": "vis.py", "w": "vis.py", "p": "choice.py"}.get(s["extra"], "kaggle.py")).read_text(encoding="utf-8").replace("__FILES__", repr({n: (ROOT / "web" / n if n == "phrases.txt" else C / n).read_text(encoding="utf-8") for n in use}), 1).replace("__STAGE__", s["extra"], 1)
    src = source(s)
    if long: src["kernel_sources"] = src["kernel_sources"] + ([f"{USER}/kuchipaku-n"] if s["extra"] == "p" else [f"{USER}/kuchipaku-e", f"{USER}/kuchipaku-n"] if s["extra"] in ("v", "w") else [f"{USER}/kuchipaku-t{i}" for i in s["sources"]])
    with tempfile.TemporaryDirectory() as d:
        Path(d, "run.py").write_text(code, encoding="utf-8")
        Path(d, "kernel-metadata.json").write_text(json.dumps({
            "id": f"{USER}/kuchipaku-{s['extra']}", "title": f"kuchipaku-{s['extra']}", "code_file": "run.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "competition_sources": [], "model_sources": [], **src}))
        c, out = kaggle("push", "-p", d)
    print(out)
    if c == 0 and "successfully pushed" in out: s["running"] = s["extra"]
    elif WAIT.search(out): print("Kaggle側の制限で待ち。次の回でもう一度送ります")
    else: fail(s, "Kaggleに送れませんでした", out)


WEB = r'''# 学習済みモデルをブラウザ用に変換する（GPUは使わない）
import glob, os, subprocess, sys, tarfile
W = "/tmp/kuchi"; os.makedirs(f"{W}/ckpt", exist_ok=True); os.chdir(W)
sh = lambda c: subprocess.run(c, shell=True, check=True)
sh("[ -d multivsr ] || git clone -q --depth 1 https://github.com/Sindhu-Hegde/multivsr")
sh(f"{sys.executable} -m pip install -q einops linear-attention-transformer==0.19.1 onnx onnxruntime")
if not os.path.exists("ckpt/visual.pth"):
    sh("wget -q -O v.part https://www.robots.ox.ac.uk/~vgg/research/vtp-for-lip-reading/checkpoints/extended_train_data/feature_extractor.pth && mv v.part ckpt/visual.pth")
state = glob.glob("/kaggle/input/**/kuchipaku_state.bin", recursive=True)
old = [f for f in state if "kuchipaku-colab" in f] if any("kuchipaku-colab" not in f for f in state) else []      # 一覧から選ぶ学習をする前のモデル。文の出やすさの計算に使う
if old:
    os.makedirs("prior", exist_ok=True); state = [f for f in state if f not in old]
    with tarfile.open(old[0]) as t: t.extract("data/model.pt", f"{W}/prior", filter="data")
if state:
    with tarfile.open(max(state, key=os.path.getmtime)) as t:
        t.extract("data/model.pt", W, filter="data")
        if "data/cache/clips.pt" in t.getnames(): t.extract("data/cache/clips.pt", W, filter="data")
        if "data/visual.pth" in t.getnames(): t.extract("data/visual.pth", W, filter="data"); os.replace("data/visual.pth", "ckpt/visual.pth")      # 日本語の口で学習し直した目
else:                                      # まだ学習していないので、元モデルをそのまま使う
    os.makedirs("data", exist_ok=True)
    if not os.path.exists("data/model.pt"): sh("wget -q -O m.part https://www.robots.ox.ac.uk/~vgg/research/multivsr/model.pth && mv m.part data/model.pt")
FILES = __FILES__
for n, c in FILES.items(): open(n, "w", encoding="utf-8").write(c)
sh(f"MULTIVSR={W}/multivsr KUCHI={W} {sys.executable} export.py ckpt/visual.pth data/model.pt /kaggle/working/m data/cache/clips.pt phrases.txt prior/data/model.pt")
'''


def web_script():
    cells = ["".join(c["source"]) for c in json.loads((ROOT / "notebook.ipynb").read_text(encoding="utf-8"))["cells"]]
    code = next(c for c in cells if c.startswith("%%writefile /tmp/kuchi/kuchipaku.py")).split("\n", 1)[1]
    return WEB.replace("__FILES__", repr({"kuchipaku.py": code, "export.py": (ROOT / "export.py").read_text(encoding="utf-8"), "phrases.txt": (ROOT / "web/phrases.txt").read_text(encoding="utf-8")}))


def web(s):
    """新しいモデルができたら変換を送り、終わったらページの更新を頼む"""
    w = s["web"]
    name = f"{USER}/kuchipaku-web"
    if w["running"]:
        code, out = kaggle("status", name)
        print(out)
        if code == 0 and "COMPLETE" in out.upper():
            w.update(running=False, fails=0, live=w["run"])
            if os.environ.get("GITHUB_OUTPUT"):
                with open(os.environ["GITHUB_OUTPUT"], "a") as f: f.write("web=1\n")
            print("ブラウザ用のモデルができました")
        elif code == 0 and re.search("ERROR|CANCEL_ACK", out.upper()):
            w.update(running=False, fails=w["fails"] + 1)
            log = kaggle("logs", name)[1]
            RESULTS.mkdir(exist_ok=True); (RESULTS / "last_web_error.txt").write_text(log[-6000:] + "\n", encoding="utf-8")
            if w["fails"] == 3: notify("ブラウザ用の変換が止まりました", f"```\n{log[-1500:]}\n```")
    if not w["running"] and w["live"] != s["trained"] and w["fails"] < 3:
        with tempfile.TemporaryDirectory() as d:
            Path(d, "web.py").write_text(web_script(), encoding="utf-8")
            Path(d, "kernel-metadata.json").write_text(json.dumps({
                "id": name, "title": "kuchipaku-web", "code_file": "web.py", "language": "python", "kernel_type": "script",
                "is_private": True, "enable_gpu": False, "enable_internet": True, "competition_sources": [], "model_sources": [],
                **(source(s) if s["trained"] else {"kernel_sources": []}), "dataset_sources": [f"{USER}/kuchipaku-colab"] if s["trained"] else []}))
            code, out = kaggle("push", "-p", d)
        print(out)
        if code == 0 and "successfully pushed" in out: w.update(running=True, run=s["trained"])
        elif not WAIT.search(out): w["fails"] += 1


def fail(s, why, log):
    s["fails"] += 1
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "last_error.txt").write_text(f"{why}\n\n{log[-6000:]}\n", encoding="utf-8")
    print(f"{why}（{s['fails']}回目）\n{log[-3000:]}")
    if s["fails"] >= 3:
        s["stopped"] = True
        notify("口パク学習が止まりました", f"{why}\n\n```\n{log[-1500:]}\n```\n直したら state.json の stopped を false、fails を 0 に戻すと再開します。")


def keep_log(slot):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "last_log.txt").write_text(tidy(kaggle("logs", f"{USER}/kuchipaku-{slot}")[1])[-20000:] + "\n", encoding="utf-8")


def finish(s):
    """成功した実行の結果を受け取り、次にやることを決める"""
    slot = s["running"]
    with tempfile.TemporaryDirectory() as d:
        code, out = kaggle("output", f"{USER}/kuchipaku-{slot}", "-p", d, "--file-pattern", r"^(summary\.json|result\.txt)$")
        f = Path(d, "summary.json")
        if not f.exists():
            if code: return print(f"結果をまだ受け取れません。次の回でもう一度\n{out}")
            s["running"] = None
            return fail(s, "結果のファイルがありません", out)
        r = json.loads(f.read_text())
        s["runs"] += 1
        RESULTS.mkdir(exist_ok=True)
        if Path(d, "result.txt").exists() and r["mode"] != "収集だけ":
            (RESULTS / f"{s['runs']:02d}_{r['target']}min.txt").write_text(Path(d, "result.txt").read_text(encoding="utf-8"), encoding="utf-8")
    done(s, slot, r)


def colab(s):
    """Colabで学習しているあいだは、結果がデータとして戻ってくるのを待つ"""
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["kaggle", "datasets", "download", f"{USER}/kuchipaku-colab", "-f", "summary.json", "-p", d], capture_output=True)
        f = Path(d, "summary.json")
        if f.exists():
            r = json.loads(f.read_text())
            if r.get("at", 1) > s.get("colab_at", 0):       # 前に受け取ったものと同じなら、新しい結果を待つ
                s.update(colab=0, colab_at=r.get("at", 1)); s["runs"] += 1
                keep = {k: s.get(k) for k in ("running", "extra")}; done(s, "colab", r); s.update(keep); return      # Kaggleで動いているものは、そのまま続ける
    if time.time() > s["colab"]: s["colab"] = 0; print("Colabの結果が来ないので、Kaggleで学習します")
    else: print("Colabの学習を待っています")


def done(s, slot, r):
    was = s["good"]
    s.update(good=slot, running=None, fails=0)
    if slot != "colab": keep_log(slot)
    s["history"].append(r)
    print("結果:", r)
    if r["mode"] == "収集だけ":
        same = [h for h in s["history"] if h["target"] == r["target"] and h["mode"] == r["mode"]]
        if r["minutes"] >= r["target"] * 0.95: s["phase"] = "train"
        elif r.get("blocked"):                    # YouTubeに断られた。すぐ繰り返さず、集まったぶんで学習するか1日空ける
            s["wait"] = time.time() + 86400
            if r["minutes"] >= 20: s["phase"] = "train"
            print("YouTubeに断られたので、次に集めるのは1日空けてから")
        elif len(same) >= 2 and same[-1]["minutes"] - same[-2]["minutes"] < 1:      # これ以上は集まらない
            if r["minutes"] < 10: return fail(s, f"動画が{r['minutes']}分しか集まりません", "")
            s.update(phase="train", dry=True)
        return
    side = bool(s.get("extra")) or slot == "colab"      # YouTubeの収集とは別に走らせたぶん。段階は進めない
    s["extra"] = None
    best = min((h["after"] for h in s["history"][:-1] if h.get("after") and h["finished"]), default=999)
    old = r.get("old", {}).get("学習に使っていない動画", best)       # いまのモデルを同じ文で測った値。なければ、これまでの一番いい値
    both = r.get("old") and sum(v[1] for v in r["groups"].values()) < sum(r["old"].values()) - 1.5 and r["after"] < old + 1      # YouTubeの人がほぼ同じで、全体では良くなっているなら使う
    if r["finished"] and side and not both and r["after"] > max(old, best) + .3:      # いまのモデルより悪いなら、ページも続きの元も変えない
        s["good"] = was; return print(f"いまのモデルのほうがよいので、使いません（{r['after']:.1f}% / いま {max(old, best):.1f}%）")
    s["trained"] += 1
    if not r["finished"]: return                 # 時間切れ。次も学習の続き
    msg = (f"動画 {r['minutes']}分・{r['clips']}文で学習完了\n文字誤り率（学習に使っていない動画）: {r['before']:.1f}% → {r['after']:.1f}%\n"
           "モデルの場所: https://www.kaggle.com/" + (f"datasets/{USER}/kuchipaku-colab" if slot == "colab" else f"code/{USER}/kuchipaku-{slot}/output"))
    if side: pass
    elif s["level"] + 1 < len(TARGETS) and not s["dry"]: s.update(level=s["level"] + 1, phase="collect")
    else: s["done"] = True
    notify("口パク学習が全部終わりました" if s["done"] else f"口パク学習 {r['target']}分ぶん完了", msg)


def main():
    if not os.environ.get("KAGGLE_API_TOKEN"): return print("KAGGLE_API_TOKEN がまだ登録されていません。登録されるまで待ちます")
    s = {"good": None, "running": None, "phase": "collect", "level": 0, "runs": 0, "trained": 0, "fails": 0, "dry": False, "stopped": False,
         "done": False, "history": [], "web": {"run": -1, "running": False, "fails": 0, "live": -1}}
    if STATE.exists(): s.update(json.loads(STATE.read_text(encoding="utf-8")))
    if s["done"] or s["stopped"]:
        print("終了済み" if s["done"] else "停止中（results/last_error.txt）")
        web(s); return save(s)
    if s["good"] and s["good"] != "colab" and not (RESULTS / "last_log.txt").exists(): keep_log(s["good"])
    if s["running"]:
        code, out = kaggle("status", f"{USER}/kuchipaku-{s['running']}")
        print(out)
        m = re.search(r'status "?(?:KernelWorkerStatus\.)?(\w+)', out)
        st = m.group(1).upper() if m and code == 0 else "?"
        if st == "COMPLETE" and s["running"] == "e": s.update(running=None, extra="v", fails=0); (RESULTS / "last_log.txt").write_text(tidy(kaggle("logs", f"{USER}/kuchipaku-e")[1])[-20000:] + "\n", encoding="utf-8")      # 顔の切り出しが終わったので、続けて学習へ
        elif st == "COMPLETE": finish(s)
        elif st in ("ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED"):
            log = kaggle("logs", f"{USER}/kuchipaku-{s['running']}")[1]
            s["running"] = None
            fail(s, f"Kaggleの実行が止まりました（{st}）", out + "\n" + log)
        elif st == "RUNNING": peek(f"{USER}/kuchipaku-{s['running']}")
        else: print("順番待ちか、状態を確認できません。次の回を待ちます")
    if s.get("colab"): colab(s)
    if s.get("takes"): takes(s)
    for key in ("lab", "lab2", "lab3", "v", "w", "p", "q", "talk0", "talk1", "talk2", "talk3", "hear0", "hear1", "hear2", "hear3", "choose", "daily", "mouth",
                "more0", "more1", "more2", "more3", "hear4", "hear5", "hear6", "hear7", "choose2", "mouth2", "mouth3", "prep", "ia", "hoku", "hoku0", "hoku1", "hoku2", "hoku3", "hear20", "hear21", "hear22", "hear23", "choose3", "mouth4", "move", "big", "big2", "bigweb", "bigweb4"):      # talk = 会見以外の話し声を切り出す（colab/talk.py）
        if s.get(key): lab(s, key)
    web(s)                             # 次の学習を始める前に、いまのモデルを変換に回す
    if not (s["running"] or s["done"] or s["stopped"] or (s.get("colab") and s.get("extra") != "n")): push(s)
    save(s)


if __name__ == "__main__":
    main()
