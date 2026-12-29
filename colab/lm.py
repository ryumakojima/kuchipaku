"""小さい言語モデルで候補を選び直すと、どれだけ誤りが減るかを測る（CPUだけ）。前の文を見せたとき（文脈あり）も測る"""
import glob, json, math, os, random, subprocess, sys, tarfile, time
FILES = __FILES__
W = os.environ.setdefault("KUCHI", "/tmp/kuchi"); INPUT = os.environ.get("INPUT", "/kaggle/input"); OUT = os.environ.get("OUT", "/kaggle/working"); os.environ.setdefault("MULTIVSR", f"{W}/multivsr"); T0 = time.time()
os.makedirs(W, exist_ok=True); sh = lambda c: subprocess.run(c, shell=True, check=True); say = lambda *a: print(f"[{(time.time() - T0) / 60:.0f}分]", *a, flush=True)
for n, c in FILES.items(): open(f"{W}/{n}", "w", encoding="utf-8").write(c)
LMS = ["ku-nlp/gpt2-small-japanese-char", "llm-jp/llm-jp-3-150m", "llm-jp/llm-jp-3-440m", "LiquidAI/LFM2-350M", "sbintuitions/sarashina2.2-0.5b", "Qwen/Qwen3-0.6B-Base", "SakanaAI/TinySwallow-1.5B"]; N = 24

def main():
    sh(f"{sys.executable} -m pip install -q openai-whisper einops linear-attention-transformer==0.19.1 sentencepiece"); sh(f"[ -d {W}/multivsr ] || git clone -q --depth 1 https://github.com/Sindhu-Hegde/multivsr {W}/multivsr")
    with tarfile.open(max([f for f in glob.glob(f"{INPUT}/**/kuchipaku_state.bin", recursive=True) if "kuchipaku-n" not in f], key=os.path.getmtime)) as t: t.extractall(W, filter="data")
    sys.path.insert(0, W); import torch, kuchipaku as k
    B = f"{W}/data"; who = k.load_others(f"{B}/collect/clips.csv"); cache = torch.load(f"{B}/cache/clips.pt", weights_only=False); yt = [{**c, "src": who[a[0]]} for a, cs in cache["clips"].items() if who.get(a[0], "").startswith("http") for c in cs]
    press = torch.load(glob.glob(f"{INPUT}/**/long.pt", recursive=True)[0], weights_only=False); far = lambda s: int(__import__("hashlib").md5(s.encode()).hexdigest(), 16) % 8 == 0
    def chain(clips):                                       # 同じ場面の、すぐ前の文を文脈としてつける
        out = []
        for c in clips:
            past = ""
            for p in k.pieces(c): out.append({**p, "past": past[-60:]}); past += p["text"]
        return out
    val = {"YouTubeの人": chain(k.split(yt)[1]), "会見の人": random.Random(0).sample(P := chain([c for c in press if far(c["src"])]), min(120, len(P)))}; m = k.load_reader(f"{B}/model.pt").eval(); say({g: len(x) for g, x in val.items()})
    R = {}
    for g, x in val.items():
        R[g] = []
        for i, c in enumerate(x):
            t = k.read(m, c["feats"][0], beam=N, n=N) or [""]
            with torch.no_grad(): L = [-k.loss_of(m, [{"feats": c["feats"][:1], "text": h}], False).item() * (len(k.tok.encode(k.spell(h))) + 1) if h else -99 for h in t]
            R[g].append({"ref": c["text"], "past": c["past"], "c": t, "lip": L, "lm": {}})
            if i % 40 == 0: say("候補", g, i)
        n = sum(len(r["ref"]) for r in R[g]); say(f"{g}: そのまま {100 * sum(k.cer(r['ref'], r['c'][0]) for r in R[g]) / n:.1f}% / 候補の中の最良 {100 * sum(min(k.cer(r['ref'], h) for h in r['c']) for r in R[g]) / n:.1f}%")
    json.dump(R, open(f"{OUT}/cands.json", "w"), ensure_ascii=False); del m; report(R, "口だけ", None, k)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    for name in LMS:
        try:
            tk = AutoTokenizer.from_pretrained(name, trust_remote_code=False); lm = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval(); size = sum(p.numel() for p in lm.parameters()) / 1e6; t0 = time.time(); cnt = 0
            @torch.no_grad()
            def lp(ts):
                I = [tk(x, add_special_tokens=False).input_ids for x in ts]; b = tk.bos_token_id if tk.bos_token_id is not None else (tk.eos_token_id if tk.eos_token_id is not None else tk.cls_token_id); I = [[b] + i for i in I]; T = max(map(len, I)); X = torch.tensor([i + [b] * (T - len(i)) for i in I]); A = torch.tensor([[1] * len(i) + [0] * (T - len(i)) for i in I])
                p = lm(input_ids=X, attention_mask=A).logits[:, :-1].float().log_softmax(-1).gather(2, X[:, 1:, None])[..., 0]; return ((p * A[:, 1:]).sum(1)).tolist()
            for rs in R.values():
                for r in rs:
                    r["lm"]["n"] = lp(r["c"]); q = r["past"]; z = lp([q] + [q + h for h in r["c"]]) if q else None; r["lm"]["y"] = [a - z[0] for a in z[1:]] if z else r["lm"]["n"]; cnt += 1
            say(f"== {name} {size:.0f}M 1文{(time.time() - t0) / cnt:.2f}秒"); report(R, "文脈なし", "n", k); report(R, "文脈あり", "y", k); del lm
        except Exception as e: say(name, "だめ:", str(e)[:200])
    say("全部おわり")

def report(R, title, key, k):
    """混ぜる強さは、半分の文で決めて、もう半分で測る"""
    grid = [(a, b) for a in ([0] if key is None else [0, .1, .2, .3, .45, .6, .8, 1, 1.3]) for b in (-1, -.5, 0, .5, 1, 1.5, 2, 3)]
    def pick(r, a, b): s = [l + a * (r["lm"][key][i] if key else 0) + b * len(h) for i, (l, h) in enumerate(zip(r["lip"], r["c"]))]; return r["c"][s.index(max(s))]
    err = lambda rs, w: sum(k.cer(r["ref"], pick(r, *w)) for r in rs)
    for g, rs in R.items():
        A, B = rs[::2], rs[1::2]; wa, wb = (min(grid, key=lambda w: err(x, w)) for x in (A, B)); n = sum(len(r["ref"]) for r in rs); say(f"  {title} {g}: {100 * (err(A, wb) + err(B, wa)) / n:.1f}%  強さ {wa} {wb}")

if __name__ == "__main__": main()
