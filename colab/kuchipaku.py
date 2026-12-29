"""日本語の口パク読み取り: 動画 → 口元切り出し → 自動ラベル → 学習 → 読み取り"""
import os, sys, csv, glob, hashlib, json, math, random, re, shutil, subprocess, tempfile, time, types, unicodedata
import cv2, numpy as np, torch, torch.nn.functional as F
from scipy.signal import medfilt

REPO = os.environ.get("MULTIVSR", "/content/multivsr")
sys.path[:0] = [REPO, f"{REPO}/preprocess"]
import warnings
warnings.filterwarnings("ignore", message=".*CUDA is not available.*")
warnings.filterwarnings("ignore", message=".*was resized.*")
# search.py が必要とする関数だけ渡す（元の dataloader はコマンド引数を読むため使わない）
_dl = types.ModuleType("dataloader")
_dl.subsequent_mask = lambda n: torch.tril(torch.ones(1, n, n, dtype=torch.uint8)) == 1
sys.modules["dataloader"] = _dl
from models import build_model, build_visual_encoder
from tokenizer import get_tokenizer
from search import beam_search

DEV = "cuda" if torch.cuda.is_available() else "cpu"
TMP = tempfile.gettempdir()
FPS, VIDEO_EXT = 25, (".mp4", ".mov", ".m4v", ".avi", ".webm", ".mkv")
tok = get_tokenizer()
PROMPT = tok.encode("<|startoftranscript|><|ja|><|transcribe|><|notimestamps|>")
EOT = tok.encode("<|endoftext|>")[0]
assert len(PROMPT) == 4 and PROMPT[0] == 50258 and PROMPT[1] == 50266, PROMPT

# ---------- 動画と顔 ----------
def to_25fps(src, dst):
    vf = "fps=25,scale='if(gt(iw,ih),-2,min(720,iw))':'if(gt(iw,ih),min(720,ih),-2)'"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-vf", vf, "-pix_fmt", "yuv420p",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-ac", "1", "-ar", "16000", dst], check=True)

def frames_of(path):
    cap = cv2.VideoCapture(path)
    while True:
        ok, f = cap.read()
        if not ok: break
        yield f
    cap.release()

_det = None
def detector():
    global _det
    if _det is None:
        import detectors.s3fd as s
        _det = s.S3FD.__new__(s.S3FD); _det.device = DEV      # 重みが旧形式なので自分で読み込む
        _det.net = s.S3FDNet(device=DEV).to(DEV)
        _det.net.load_state_dict(torch.load(f"{REPO}/preprocess/detectors/s3fd/weights/sfd_face.pth",
                                            map_location=DEV, weights_only=False))
        _det.net.eval()
    return _det

def face_track(path, every=5):
    """一番大きい顔を追い、(x, y, 半径) をフレームごとに返す。顔がない所は NaN"""
    idx, box, n = [], [], 0
    for i, f in enumerate(frames_of(path)):
        n = i + 1
        if i % every: continue
        sc = min(1.0, 480 / max(f.shape[:2]))
        d = detector().detect_faces(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), conf_th=0.8, scales=[sc])
        if len(d):
            b = max(d, key=lambda b: (b[2]-b[0]) * (b[3]-b[1]))
            idx.append(i); box.append([(b[0]+b[2])/2, (b[1]+b[3])/2, max(b[2]-b[0], b[3]-b[1])/2])
    out = np.full((n, 3), np.nan)
    if not idx: return out
    idx, box, t = np.array(idx), np.array(box), np.arange(n)
    near = np.abs(t[:, None] - idx[None]).min(1) <= FPS      # 1秒以上見失ったら使わない
    for k in range(3):
        v = np.interp(t, idx, box[:, k])
        out[:, k] = medfilt(np.pad(v, 6, mode="edge"), 13)[6:-6]
    out[~near] = np.nan
    return out

FRAMING = "wide"
def crop_face(f, x, y, s, framing=None):
    """160px の顔。wide = 公式サンプル動画と同じ構図、tight = 公式の前処理コードと同じ構図"""
    p = int(s * 1.8) + 1
    f = cv2.copyMakeBorder(f, p, p, p, p, cv2.BORDER_CONSTANT, value=(110, 110, 110))
    x, y = x + p, y + p
    r, cy = (1.75*s, y) if (framing or FRAMING) == "wide" else (1.4*s, y + 0.4*s)
    face = f[max(0, int(cy-r)):int(cy+r), max(0, int(x-r)):int(x+r)]
    return cv2.cvtColor(cv2.resize(face, (160, 160), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)

# ---------- ラベル ----------
def clean(t):
    t = unicodedata.normalize("NFKC", t).lower()
    return re.sub(r"[、。,.!?！？「」『』（）()\[\]…・\"“”~〜♪\s]+", "", t)

def spell(t): return " ".join(t)           # 元モデルは「そ れ は」のように1文字ずつ空白で区切った文で学習されている

VER = 2           # 文の切り方や学習のしかたを変えたら増やす。増やすと、前回の重みを使わず元モデルから学習し直す
LIMIT = 20        # 元モデルが一度に書けるのは20文字くらいまで。これより長い文は、ここまでに切って使う

def spread(words):
    """単語の時刻（始まり, 終わり, 文字）を、1文字ごとの時刻に割りふる"""
    out = []
    for a, b, w in words:
        t = clean(w); d = (b - a) / max(1, len(t)); out += [(c, a + i*d, a + (i+1)*d, i == 0) for i, c in enumerate(t)]
    return out

def timing(v, text):
    """文の1文字ごとの時刻を音声から出して、動画の横に .json で残す"""
    global _asr
    if _asr is None:
        import whisper; _asr = whisper.load_model("turbo", device=DEV)
    r = _asr.transcribe(v, language="ja", word_timestamps=True, condition_on_previous_text=False, fp16=DEV == "cuda")
    ch = spread([(w["start"], w["end"], w["word"]) for q in r["segments"] for w in q["words"]])
    if cer(text, "".join(c[0] for c in ch)) > .25 * len(text): ch = []
    with open(os.path.splitext(v)[0] + ".json", "w", encoding="utf-8") as f: json.dump(ch, f, ensure_ascii=False)
    return ch

def chars_of(v, text):
    p = os.path.splitext(v)[0] + ".json"
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f: return [(x, a, b, h) for c, a, b, h in json.load(f) for x in clean(c)]
    return timing(v, text) if len(text) > LIMIT + 1 else None

def crop(c, i, j):
    """文の i〜j 文字目だけを、映像ごと切り出す"""
    ch = c["chars"]; a, b = max(0, int(ch[i][1]*FPS) - 3), math.ceil(ch[j-1][2]*FPS) + 3
    return {**c, "feats": [x[a:b] for x in c["feats"]], "text": "".join(q[0] for q in ch[i:j]), "chars": None}

def cuts(ch):
    """20文字以内に、単語の切れ目で分ける → [(何文字目から, 何文字目まで)]"""
    out, i = [], 0
    while i < len(ch):
        j = min(len(ch), i + LIMIT)
        while i + 8 < j < len(ch) and not ch[j][3]: j -= 1
        if j - i >= 4: out.append((i, j))
        i = j
    return out

def pieces(c):
    """20文字以内に分けた文（確認用。いつも同じ切り方）"""
    ch = c.get("chars")
    if ch is None: return [c] if len(c["text"]) <= LIMIT + 4 else []
    return [p for p in (crop(c, i, j) for i, j in cuts(ch)) if len(p["feats"][0]) >= 10]

def moving(c):
    """毎回ちがう場所から、20文字以内を切り出す（学習用）"""
    ch, out = c.get("chars"), []
    if ch is None: return [c] if len(c["text"]) <= LIMIT + 4 else []
    for _ in range(max(1, round(len(ch) / LIMIT))):
        n = min(len(ch), random.choice([6, 9, 12, 15, 18, LIMIT, LIMIT, LIMIT])); i = random.randint(0, len(ch) - n)
        if n >= 2: out.append(crop(c, i, i + n))
    return [p for p in out if len(p["feats"][0]) >= 10]

def split_words(words, max_s=6.0, pause=0.35):
    """単語の時刻から、間の切れ目または6秒ごとに区切る"""
    out, cur = [], []
    def flush():
        if cur:
            t = clean("".join(w["word"] for w in cur)); a, b = cur[0]["start"], cur[-1]["end"]
            if len(t) >= 2 and 0.5 <= b-a <= 12 and len(t)/(b-a) < 16: out.append((a, b, t))
    for w in words:
        if cur and (w["start"]-cur[-1]["end"] > pause or w["end"]-cur[0]["start"] > max_s):
            flush(); cur = []
        cur.append(w)
    flush()
    return out

_asr = None
def auto_label(path):
    global _asr
    if _asr is None:
        import whisper; _asr = whisper.load_model("turbo", device=DEV)
    r = _asr.transcribe(path, language="ja", word_timestamps=True, condition_on_previous_text=False, fp16=DEV == "cuda")
    words = [w for s in r["segments"] if s["no_speech_prob"] < 0.6 and s["avg_logprob"] > -1.0
             and s["compression_ratio"] < 2.4 for w in s["words"]]
    return split_words(words)

# ---------- モデル ----------
def _strip(sd, pre=""):
    out = {}
    for k, v in sd.items():
        k = k.removeprefix("module.")
        if pre and not k.startswith(pre): continue
        out[k.removeprefix(pre)] = v
    return out

def load_file(path):
    try: return torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except RuntimeError: return torch.load(path, map_location="cpu", weights_only=False)      # 旧形式

def load_visual(path):
    m = build_visual_encoder()
    m.load_state_dict(_strip(load_file(path)["state_dict"], "face_encoder."))
    return m.to(DEV).eval()

def load_reader(path):
    global FRAMING
    m, ck = build_model(), load_file(path)
    m.load_state_dict(_strip(ck["state_dict"])); FRAMING = ck.get("framing", FRAMING)
    return m.to(DEV)

def amp(): return torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda")

@torch.no_grad()
def features(vis, faces, flip=False, dx=0, dy=0, gain=1.0):
    """faces: (T,160,160,3) uint8 → (T,512)"""
    x = torch.from_numpy(faces[:, 32+dy:128+dy, 32+dx:128+dx].copy()).to(DEV).float().div_(255).mul_(gain).clamp_(0, 1)
    if flip: x = x.flip(2)
    x = x.permute(3, 0, 1, 2)[None]
    out = []
    for i in range(0, x.shape[2], 14*FPS):
        with amp(): out.append(vis(x[:, :, i:i+14*FPS])[0].float().cpu())
    return torch.cat(out)

# ---------- 前処理 ----------
def spans_of(v, tmp):
    """25fps に変換し、顔の位置と「何秒から何秒まで何と言ったか」を出す"""
    txt = os.path.splitext(v)[0] + ".txt"
    to_25fps(v, tmp); tr = face_track(tmp)
    seg = [(0, len(tr)/FPS, clean(open(txt, encoding="utf-8-sig").read()))] if os.path.exists(txt) else auto_label(tmp)
    spans = []
    for a, b, t in seg:
        i, j = max(int(a*FPS)-3, 0), min(math.ceil(b*FPS)+3, len(tr))
        if j-i >= 10 and t and not np.isnan(tr[i:j]).any(): spans.append((i, j, t))
    return tr, spans

def cut(tmp, tr, spans, vis, copies, framing):
    got, buf = [], {k: [] for k in range(len(spans))}
    for fi, f in enumerate(frames_of(tmp)):
        if not buf: break
        hit = [k for k in buf if spans[k][0] <= fi < spans[k][1]]
        if not hit: continue
        c = crop_face(f, *tr[fi], framing)
        for k in hit:
            buf[k].append(c)
            if fi == spans[k][1]-1:
                faces = np.stack(buf.pop(k)); rnd = random.Random(k)
                fs = [features(vis, faces)] + [features(vis, faces, flip=m % 2 == 1, dx=rnd.randint(-6, 6),
                      dy=rnd.randint(-6, 6), gain=rnd.uniform(0.75, 1.25)) for m in range(1, copies)]
                got.append({"feats": [x.half() for x in fs], "text": spans[k][2]})
    return got

HELD = set()      # 元モデルも見ていない動画（MultiVSRのval/test）。あれば確認用はこれだけを使う
def load_others(clips_csv):
    """収集セルの記録（clips.csv）→ {ファイル名: 元動画}"""
    h = os.path.join(os.path.dirname(clips_csv), "heldout.txt")
    if os.path.exists(h): HELD.update(open(h, encoding="utf-8").read().split())
    if not os.path.exists(clips_csv): return {}
    with open(clips_csv, encoding="utf-8") as f: return {r["file"]: r["source"] for r in csv.DictReader(f)}

def prepare(video_dir, work, vis, model, others=None, copies=4 if DEV == "cuda" else 2, tmp=f"{TMP}/_prep.mp4"):
    """動画フォルダ → 学習用クリップ。同名の .txt があればそれを正解にする。others = 収集した他人の動画"""
    global FRAMING, _asr
    others = others or {}; os.makedirs(work, exist_ok=True)
    vids = sorted(p for p in glob.glob(f"{video_dir}/**/*", recursive=True) if p.lower().endswith(VIDEO_EXT))
    if not vids: raise SystemExit(f"動画がありません: {video_dir}")
    path = f"{work}/clips.pt"
    cache = torch.load(path, weights_only=False) if os.path.exists(path) else {"framing": None, "clips": {}}
    def save():
        torch.save(cache, f"{TMP}/_clips.pt"); shutil.copyfile(f"{TMP}/_clips.pt", path)
    def key(v):
        t = os.path.splitext(v)[0] + ".txt"
        return (os.path.basename(v), os.path.getsize(v), int(os.path.getmtime(t)) if os.path.exists(t) else 0)
    memo = {}
    def spans(v):
        if v in memo: to_25fps(v, tmp); return memo.pop(v)
        return spans_of(v, tmp)
    if cache["framing"] is None:         # 元モデルがよく読める方の構図を、いろいろな動画から最大24文で決める
        model.eval(); ls = {"wide": [], "tight": []}
        for v in random.Random(0).sample(vids, len(vids))[:40]:
            if len(ls["wide"]) >= 24: break
            try: tr, sp = spans(v)
            except Exception: continue
            memo[v] = (tr, sp)
            for fr in ls:
                with torch.no_grad(): ls[fr] += [loss_of(model, [c], False).item() for c in cut(tmp, tr, sp[:4], vis, 1, fr)]
        if not ls["wide"]: raise SystemExit("顔と日本語の音声が両方とれる動画がありません")
        ls = {a: sum(x)/len(x) for a, x in ls.items()}
        cache["framing"] = "tight" if ls["tight"] < ls["wide"] else "wide"
        print("切り出し:", cache["framing"], {a: round(x, 2) for a, x in ls.items()})
    FRAMING = cache["framing"]
    clips, last, bad = [], time.time(), 0
    for n, v in enumerate(vids):
        k, name = key(v), os.path.basename(v)
        if k not in cache["clips"]:
            try: tr, sp = spans(v); cache["clips"][k] = cut(tmp, tr, sp, vis, copies, FRAMING)
            except Exception as e:
                bad += 1; print(f"読めないので飛ばします: {name} ({str(e)[-120:]})"); continue
            if time.time()-last > 300: save(); last = time.time()
        got = cache["clips"][k]; src = others.get(name); ch = None
        if len(got) == 1 and k[2]:
            try: ch = chars_of(v, got[0]["text"])
            except Exception as e: print(f"時刻を出せないので飛ばします: {name} ({str(e)[-120:]})"); continue
        clips += [{**c, "src": src or name, "chars": ch, **({"text": "".join(q[0] for q in ch)} if ch else {})} for c in got if ch != []]
        if (n+1) % 50 == 0: print(f"  {n+1}/{len(vids)}本", flush=True)
    save(); _asr = None
    if DEV == "cuda": torch.cuda.empty_cache()
    print(f"{len(clips)}文 {sum(len(c['feats'][0]) for c in clips)/FPS/60:.1f}分 / 動画{len({c['src'] for c in clips})}本")
    return clips

def matching(model, clips, is_new):
    """記者の質問中など、口の動きと文が合っていない文を捨てる。別の動画の口で読んだときより、ちゃんと合っている文だけ残す"""
    model.eval(); new = [c for c in clips if is_new(c)]; rnd = random.Random(0); good = []
    P = [(i, p) for i, c in enumerate(new) for p in pieces(c)]; ok, al = [0]*len(new), [0]*len(new)
    for i, c in P:
        x = rnd.choice([d for _, d in rnd.sample(P, min(40, len(P))) if d["src"] != c["src"]] or [c])["feats"][0].float()
        x = F.interpolate(x.T[None], size=len(c["feats"][0]), mode="linear", align_corners=False)[0].T.contiguous()
        with torch.no_grad(): a, b = loss_of(model, [c], False).item(), loss_of(model, [{"feats": [x], "text": c["text"]}], False).item()
        al[i] += 1; ok[i] += a < b - 0.15
    good = [c for c, a, b in zip(new, ok, al) if b and a * 2 >= b]
    print(f"口と文が合っている文: {len(good)}/{len(new)}")
    return [c for c in clips if not is_new(c)] + good

# ---------- 学習 ----------
def batchify(items, train):
    xs, ys = [], []
    for c in items:
        x = (random.choice(c["feats"]) if train else c["feats"][0]).float()
        if train:
            T = max(8, int(len(x) * random.uniform(0.85, 1.2)))           # 話す速さを変える
            x = F.interpolate(x.T[None], size=T, mode="linear", align_corners=False)[0].T.contiguous()
            for _ in range(2):                                            # 一部を隠す
                w = random.randint(0, min(8, T//6)); s = random.randint(0, T-w); x[s:s+w] = 0
        xs.append(x); ys.append(torch.tensor(PROMPT + tok.encode(spell(c["text"])) + [EOT]))
    T, L = max(map(len, xs)), max(map(len, ys))
    X = torch.zeros(len(xs), T, 512); M = torch.zeros(len(xs), 1, T, dtype=torch.long)
    Y = torch.full((len(ys), L), -100)
    for i, (x, y) in enumerate(zip(xs, ys)): X[i, :len(x)] = x; M[i, 0, :len(x)] = 1; Y[i, :len(y)] = y
    return X.to(DEV), M.to(DEV), Y.to(DEV)

SMOOTH = 0.0      # 正解以外の文字にも少し確率を配る量（0.1と比べて、誤り率はほぼ同じ）
def loss_of(model, items, train):
    X, M, Y = batchify(items, train)
    inp = Y[:, :-1].clamp(min=0); out = Y[:, 1:].clone(); out[:, :len(PROMPT)-1] = -100
    L = inp.shape[1]
    tm = (Y[:, None, :-1] != -100) & _dl.subsequent_mask(L).to(DEV)
    with amp(): logits = model(X, inp, M, tm.long())
    return F.cross_entropy(logits.float(), out.reshape(-1), ignore_index=-100, label_smoothing=SMOOTH if train else 0.0)

def cer(ref, hyp):
    d = list(range(len(hyp)+1))
    for i, r in enumerate(ref, 1):
        p, d[0] = d[0], i
        for j, h in enumerate(hyp, 1): p, d[j] = d[j], min(d[j]+1, d[j-1]+1, p+(r != h))
    return d[-1]

@torch.no_grad()
def read(model, feats, beam=10, n=3):
    model.eval()
    x = feats.float()[None].to(DEV); m = torch.ones(1, 1, x.shape[1], dtype=torch.long, device=DEV)
    with amp():
        enc, m = model.encode(x, m)
        outs, _ = beam_search(model=model, size=beam, bos_index=PROMPT, eos_index=EOT, pad_index=0,
                              encoder_output=enc, src_mask=m, max_output_length=20 + 20*x.shape[1]//FPS, n_best=beam)
    res = []
    for o in outs[0]:
        t = re.sub(r"[\s\ufffd]+", "", tok.decode(o.tolist(), skip_special_tokens=True))
        if t and t not in res: res.append(t)
    return res[:n]

def score(model, clips):
    clips = clips[:100]
    e = sum(cer(c["text"], (read(model, c["feats"][0], n=1) or [""])[0]) for c in clips)
    return min(100.0, 100 * e / max(1, sum(len(c["text"]) for c in clips)))

def split(clips):
    """確認用を分ける。元動画ごと丸ごと分けるので、確認は必ず「学習に使っていない動画」で行う"""
    h = lambda t: int(hashlib.md5(t.encode()).hexdigest(), 16)
    by = {}
    for c in clips: by.setdefault(c["src"], []).append(c)
    names = sorted(by, key=h)
    if len(names) < 4: raise SystemExit("動画が4本以上必要です。収集を続けてください")
    held = {x for x in names if x in HELD}
    if len(held) < 4: held = {x for x in names if x in HELD or h(x) % 12 == 0} or {names[0]}      # 約12人に1人。名前で決まるので、動画を足しても変わらない
    val = [c for x in names if x in held for c in by[x]]
    val.sort(key=lambda c: h(c["src"] + c["text"]))      # いろいろな人が混ざる順にする
    return [c for x in names if x not in held for c in by[x]], val

def groups_of(clips):
    """学習用の文と、確認用の文（YouTubeの人・会見の人）に分ける"""
    tr, val = split(clips); small = lambda cs: [p for c in cs for p in pieces(c)]; h = lambda t: int(hashlib.md5(t.encode()).hexdigest(), 16)
    groups = {"学習に使っていない動画": small(val)}
    far = {x for x in {c["src"] for c in tr if not c["src"].startswith("http")} if h(x) % 8 == 0}      # YouTube以外の動画も、一部の人は確認用に回す
    if len(far) >= 4:
        groups["会見など"] = sorted(small([c for c in tr if c["src"] in far]), key=lambda c: h(c["src"] + c["text"]))[:120]; tr = [c for c in tr if c["src"] not in far]
    return tr, groups

FR, MOST = 1000, 8      # 1回に載せる量（文の長さの合計と文の数）。データが多いときは増やす
def pack(clips, frames=None, most=None, shuffle=True):
    """長さの近い文をまとめる。1回に載せる量（文数×最長フレーム）を抑え、必要なメモリに上限をかける"""
    n = lambda c: len(c["feats"][0]); frames, most = frames or FR, most or MOST
    order = sorted(clips, key=lambda c: n(c) * (random.uniform(0.85, 1.15) if shuffle else 1))
    out, cur = [], []
    for c in order:
        if cur and (len(cur) >= most or max(map(n, cur + [c])) * (len(cur)+1) > frames): out.append(cur); cur = []
        cur.append(c)
    if cur: out.append(cur)
    if shuffle: random.shuffle(out)
    return out

def fingerprint(clips):
    h = hashlib.md5()
    for c in clips: h.update(f"{c['src']}|{c['text']}|{len(c['feats'][0])}\n".encode())
    return h.hexdigest()

def train(model, clips, save, epochs=40, lr=5e-5, patience=5, save_every=600, max_hours=None, ema=0.0):
    """追加学習。途中経過を save + ".progress" に残し、同じ動画なら次回は続きから始める。
    save は学習が終わったときだけ書きかえるので、途中で切れても前の完成品は残る
    ema = 重みの平均をとる強さ（0.999なら、だいたい直近1000回ぶんの平均）。0なら平均しない"""
    if len(clips) < 10: raise SystemExit(f"使える文が{len(clips)}文しかありません。動画を足してください。")
    global FRAMING
    fp, rfile = f"{VER}|" + fingerprint(clips), save + ".progress"
    r = torch.load(rfile, map_location="cpu", weights_only=False) if os.path.exists(rfile) else None
    warm = None
    if r and r.get("ver") != VER: print("学習のしかたを変えたので、元モデルから学習し直します"); r = None
    if r and r["fp"] != fp:              # 動画が増えたら、ゼロからではなく前回の重みから足していく
        warm = r["state"] or (load_file(save)["state_dict"] if os.path.exists(save) else None); r = None
    tr, groups = groups_of(clips)
    pick = [c for g in groups.values() for c in g]      # 学習に使っていない人で一番よく読めた回を選ぶ
    fresh = lambda: [p for c in tr for p in moving(c)]
    def report(before, after):
        t = "文字誤り率  " + "、".join(f"{a}: {before[a]:.1f}% → {after[a]:.1f}%" for a in groups) + f"\n保存先: {save}\n"
        for c in [c for g in groups.values() for c in g[:6]]: t += f"\n正解: {c['text']}\n読み: {(read(model, c['feats'][0], n=1) or ['(なし)'])[0]}\n"
        print("\n" + t)
        with open(save + ".txt", "w", encoding="utf-8") as f: f.write(t)       # 画面が消えても結果を見られるように
        return before, after
    if r and r["after"] and os.path.exists(save):
        print("この動画での学習は終わっています"); model.load_state_dict(load_file(save)["state_dict"])
        return report(r["before"], r["after"])

    for m in (model.tgt_embed, model.generator):
        for p in m.parameters(): p.requires_grad_(False)
    small = DEV == "cuda" and torch.cuda.get_device_properties(0).total_memory < 5.5 * 2**30
    if small:                            # GPUメモリが5.5GB未満なら、口の動きを読む側だけ更新する
        for p in model.decoder.parameters(): p.requires_grad_(False)
    enc = [p for m in (model.src_embed, model.encoder) for p in m.parameters()]
    opt = torch.optim.AdamW([{"params": enc, "lr": lr}] + ([] if small else [{"params": model.decoder.parameters(), "lr": lr*0.4}]),
                            weight_decay=0.01)
    ps = [p for g in opt.param_groups for p in g["params"]]
    scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
    per = len(pack(fresh(), shuffle=False)); steps, rise = epochs*per, min(200, epochs*per//10+1)
    budget = FR

    def vloss():
        model.eval()
        with torch.no_grad(): return sum(loss_of(model, b, False).item()*len(b) for b in pack(pick, shuffle=False))/len(pick)
    half = lambda sd: {k: v.detach().half().cpu().clone() for k, v in sd.items()}
    mine = lambda: half({n: p for n, p in model.named_parameters() if p.requires_grad})
    def put(x, path):
        os.makedirs(os.path.dirname(save) or ".", exist_ok=True)
        torch.save(x, f"{TMP}/_put.pt"); shutil.copyfile(f"{TMP}/_put.pt", path); os.remove(f"{TMP}/_put.pt")
    def checkpoint(after=None):
        put({"fp": fp, "ver": VER, "ep": ep, "best": best, "bad": bad, "before": before, "after": after,
             "last": None if after else mine(), "state": None if after else state}, rfile)
    def restore(sd):
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in sd: p.copy_(sd[n])

    if r and r["last"]:
        ep, best, bad, before, state = r["ep"], r["best"], r["bad"], r["before"], r["state"]; restore(r["last"])
        print(f"{ep}周目まで終わっているので、続きから学習します")
    else:
        ep, bad = 0, 0
        before = {a: score(model, g) for a, g in groups.items()}
        if warm: restore(warm); print("動画が変わったので、前回のモデルに足して学習します")
        best, state = vloss(), mine()
    r = warm = None
    last = time.time()
    print(f"学習 {len(tr)}文 / 確認用 {len(pick)}文　学習前の文字誤り率 " + "、".join(f"{a} {x:.1f}%" for a, x in before.items()))

    it0 = it = ep*per; avg = [p.detach().clone() for p in ps] if ema else None
    def swap():                          # 学習中の重みと、平均した重みを入れかえる
        if avg:
            for i, p in enumerate(ps): p.data, avg[i] = avg[i], p.data
    begin, cut = time.time(), False
    while ep < epochs and bad < patience and not cut:
        t0 = time.time(); model.train(); tot = 0; now = fresh()
        for b in pack(now):
            # 学習率: 最初と再開直後はゆっくり上げ、その後は下げていく
            f = min((it+1)/rise, (it-it0+1)/min(50, rise), 1.0) * (0.5*(1+math.cos(math.pi*min(1, it/steps))) + 0.02); it += 1
            for g, base in zip(opt.param_groups, (lr, lr*0.4)): g["lr"] = base*f
            while True:
                try:
                    opt.zero_grad(set_to_none=True); got = 0
                    for q in pack(b, budget, shuffle=False):
                        l = loss_of(model, q, True) * (len(q)/len(b)); scaler.scale(l).backward(); got += l.item()
                    break
                except torch.cuda.OutOfMemoryError:
                    if budget <= 60: raise
                    l = None
                budget //= 2; opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
                print(f"  GPUメモリに合わせて、1回に載せる量を{budget}フレームに減らします")
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(ps, 1.0); scaler.step(opt); scaler.update(); tot += got*len(b)
            if avg:
                with torch.no_grad(): torch._foreach_lerp_(avg, [p.data for p in ps], 1 - min(ema, (it-it0+1)/(it-it0+10)))
        swap(); v = vloss(); ep += 1; good = v < best; mins = (time.time()-t0)/60
        if good: best, bad, state = v, 0, mine()
        else: bad += 1
        swap()
        print(f"{ep:3d}周目  学習 {tot/len(now):.3f}  確認 {v:.3f}  1周{mins:.1f}分（最大あと{mins*(epochs-ep):.0f}分）{'  ← 最良' if good else ''}", flush=True)
        if time.time()-last > save_every: checkpoint(); last = time.time()
        cut = bool(max_hours) and time.time()-begin + mins*60 > max_hours*3600      # 次の1周が時間内に終わらないなら切り上げる
    more = cut and ep < epochs and bad < patience
    print("時間なのでここまで。次回は続きから学習します" if more else "これ以上よくならないので終了" if bad >= patience else "最後の周まで終わりました")
    if more: checkpoint()
    restore(state); after = {a: score(model, g) for a, g in groups.items()}
    put({"state_dict": half(model.state_dict()), "framing": FRAMING}, save)
    if not more: checkpoint(after)
    if DEV == "cuda": print(f"使ったGPUメモリの最大: {torch.cuda.max_memory_reserved()/2**30:.1f}GB")
    return report(before, after)

# ---------- 口パク動画を読む ----------
def read_video(path, model, vis, work=TMP):
    tmp = f"{work}/_read.mp4"; to_25fps(path, tmp); tr = face_track(tmp)
    faces = [crop_face(f, *t) for f, t in zip(frames_of(tmp), tr) if not np.isnan(t).any()]
    if len(faces) < 10: return []
    x = features(vis, np.stack(faces)); n = math.ceil(len(x)/(8*FPS)); size = math.ceil(len(x)/n)
    parts = [read(model, x[i:i+size]) for i in range(0, len(x), size)]
    if len(parts) == 1: return parts[0]
    return ["".join(p[0] for p in parts if p)]
