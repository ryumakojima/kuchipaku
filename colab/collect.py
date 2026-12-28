"""口パク学習データ収集: 動画ソース -> 1文ごとの「正面顔の短い動画 + 同名の .txt」

使い方: python collect.py config.json
"""
import csv, hashlib, json, os, random, re, shutil, subprocess, sys, time
from pathlib import Path

import cv2
import numpy as np

FPS = 25
SR = 16000
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}

DEFAULTS = {
    "out_dir": "/content/drive/MyDrive/kuchipaku/videos",
    "state_dir": "/content/drive/MyDrive/kuchipaku/collect",
    "inbox_dir": "/content/drive/MyDrive/kuchipaku/inbox",
    "work_dir": "/content/kuchipaku_work",
    "urls": [],                # 動画 / 再生リスト / チャンネルのURL
    "searches": [],            # YouTube検索ワード
    "per_source": 20,          # 再生リスト・検索1件あたり見る本数
    "use_multivsr": True,      # MultiVSRの日本語リストを使う
    "target_minutes": 60,      # 合計で集めたい長さ
    "max_minutes_per_video": 3,   # 1本から取る上限（話者の偏り防止）
    "scan_minutes": 12,        # 1本につき先頭何分まで調べるか
    "whisper_model": "large-v3-turbo",
    "min_face_px": 90,
    "turn": 0.27,              # 横向きの許容。0.5で真正面
    "shard": [0, 1],           # 何分の何を担当するか
    "min_sync": 0.20,          # 口の動きと音声の一致度（動画単位）
    "sleep_sec": 8,
}

# ---------------------------------------------------------------- 共通
def log(*a):
    print(*a, flush=True)

def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.strip()[-400:])
    return p.stdout

# ---------------------------------------------------------------- 1. ソース一覧

def list_sources(cfg):
    """自分で入れたファイル -> 指定URL -> 検索 -> MultiVSR の順に、必要になった分だけ返す"""
    inbox = Path(cfg["inbox_dir"])
    if inbox.is_dir():
        i, n = cfg["shard"]
        for p in sorted(inbox.rglob("*"))[i::n]:
            if p.suffix.lower() in VIDEO_EXT:
                h = hashlib.md5(f"{p.name}{p.stat().st_size}".encode()).hexdigest()[:10]
                yield {"key": f"in_{h}", "path": str(p)}
    for u in cfg["urls"] + [f"ytsearch{cfg['per_source']}:{q}" for q in cfg["searches"]]:
        try:
            yield from expand_url(u, cfg["per_source"])
        except Exception as e:
            log(f"一覧を取れませんでした: {u} ({str(e)[:150]})")
    if cfg["use_multivsr"]:
        yield from multivsr_japanese(cfg)

# ---------------------------------------------------------------- 2. 取得と正規化
class Blocked(Exception):
    """配信元がこの環境からの取得を断っている"""

def normalise(src, work, minutes):
    """25fps の映像と 16kHz モノラル音声にそろえる"""
    v, a = work / "v.mp4", work / "a.wav"
    limit = ["-t", str(int(minutes * 60))]
    run(["ffmpeg", "-y", "-v", "error", "-i", str(src), *limit, "-map", "0:v:0", "-an",
         "-vf", f"fps={FPS},scale=w='min(854,iw)':h=-2", "-c:v", "libx264", "-preset", "ultrafast",
         "-crf", "18", "-g", "25", "-pix_fmt", "yuv420p", str(v)])
    run(["ffmpeg", "-y", "-v", "error", "-i", str(src), *limit, "-map", "0:a:0", "-vn",
         "-af", "aresample=async=1:first_pts=0", "-ac", "1", "-ar", str(SR), str(a)])
    return v, a

def read_wav(path):
    from scipy.io import wavfile
    sr, x = wavfile.read(path)
    assert sr == SR
    return x.astype(np.float32) / 32768

# ---------------------------------------------------------------- 3. 顔
class Faces:
    def __init__(self):
        import mediapipe as mp
        self.mp = mp.solutions.face_mesh
        self.still = self.mp.FaceMesh(static_image_mode=True, max_num_faces=3, min_detection_confidence=0.5)

    def tracker(self):
        return self.mp.FaceMesh(static_image_mode=False, max_num_faces=2,
                                min_detection_confidence=0.5, min_tracking_confidence=0.5)

    @staticmethod
    def measure(lm, w, h):
        p = np.array([(q.x * w, q.y * h) for q in lm.landmark[:468]], np.float32)
        x0, y0 = p.min(0)
        x1, y1 = p.max(0)
        size = max(x1 - x0, y1 - y0)
        # 鼻先が左右の頬のどこにあるか。0.5で真正面
        l, r = p[234], p[454]
        d = r - l
        turn = float(np.dot(p[1] - l, d) / (np.dot(d, d) + 1e-6))
        tall = np.linalg.norm(p[10] - p[152]) + 1e-6
        mouth = float(np.linalg.norm(p[13] - p[14]) / tall)
        return {"cx": float((x0 + x1) / 2), "cy": float((y0 + y1) / 2), "size": float(size),
                "turn": turn, "mouth": mouth}

    def faces(self, mesh, frame):
        r = mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        h, w = frame.shape[:2]
        return [self.measure(f, w, h) for f in (r.multi_face_landmarks or [])]

TURN = 0.27


def frontal(f, min_px):
    return f["size"] >= min_px and TURN <= f["turn"] <= 1 - TURN

def without_signer(video, faces, work, n=16):
    """左に手話の人が映る会見は、右の話し手だけが残るように左を切り落とす"""
    cap = cv2.VideoCapture(str(video)); total, w = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), int(cap.get(3)); pairs = []
    for i in np.linspace(0, max(total - 2, 0), n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, fr = cap.read()
        fs = sorted(faces.faces(faces.still, fr), key=lambda f: f["cx"]) if ok else []
        if len(fs) >= 2: pairs.append((fs[-2]["cx"] + fs[-2]["size"] * 0.7, fs[-1]["cx"] - fs[-1]["size"] * 0.8))
    cap.release()
    if len(pairs) < n * 0.3: return video
    a, b = np.median(pairs, axis=0)
    if a >= b: return video
    x = int((a + b) / 2) // 2 * 2; out = work / "v2.mp4"
    run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-vf", f"crop={(w - x) // 2 * 2}:ih:{x}:0", "-c:v", "libx264", "-preset", "ultrafast",
         "-crf", "18", "-g", "25", "-pix_fmt", "yuv420p", str(out)])
    return out


def quick_check(video, faces, min_px, n=24):
    """文字起こしの前に、正面顔が1人だけ映る場面がどれくらいあるかを見る"""
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    hit = 0
    for i in np.linspace(0, max(total - 2, 0), n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if ok:
            fs = faces.faces(faces.still, fr)
            hit += len(fs) == 1 and frontal(fs[0], min_px)
    cap.release()
    return hit / n

# ---------------------------------------------------------------- 4. 文字起こしと文の切り出し
class Whisper:
    def __init__(self, name):
        from faster_whisper import WhisperModel
        try:
            self.m = WhisperModel(name, device="cuda", compute_type="float16")
            list(self.m.transcribe(np.zeros(SR, np.float32), language="ja")[0])
            log("Whisper: GPU")
        except Exception as e:
            log(f"Whisper: GPUを使えないのでCPUで動かします ({str(e)[:120]})")
            self.m = WhisperModel(name, device="cpu", compute_type="int8")

    def words(self, wav):
        segs, info = self.m.transcribe(wav, word_timestamps=True, vad_filter=True,
                                       condition_on_previous_text=False, beam_size=5)
        if info.language != "ja" or info.language_probability < 0.7:
            return []
        out = []
        for s in segs:
            if s.no_speech_prob > 0.6 or s.avg_logprob < -0.8 or s.compression_ratio > 2.4:
                continue
            out += [(w.start, w.end, w.word, w.probability) for w in (s.words or [])]
        return out

def make_sentences(words, min_s=0.9, max_s=7.0, gap=0.35):
    """単語の時刻から、息継ぎや句点の位置で 0.9-7秒の文に分ける"""
    groups, cur = [], []
    for w in words:
        if cur and (w[0] - cur[-1][1] >= gap or
                    (re.search(r"[。！？!?]$", cur[-1][2]) and cur[-1][1] - cur[0][0] >= min_s)):
            groups.append(cur)
            cur = []
        cur.append(w)
    if cur:
        groups.append(cur)

    def split(g):
        if g[-1][1] - g[0][0] <= max_s or len(g) < 2:
            return [g]
        # 長すぎる文は、中央寄りでいちばん間が空く場所で割る
        mid, half = (g[0][0] + g[-1][1]) / 2, (g[-1][1] - g[0][0]) / 2
        k = max(range(1, len(g)), key=lambda i: (g[i][0] - g[i - 1][1]) - 0.3 * abs(g[i][0] - mid) / half)
        return split(g[:k]) + split(g[k:])

    res = []
    for g in groups:
        for s in split(g):
            t0, t1 = s[0][0], s[-1][1]
            text = clean_text("".join(w[2] for w in s))
            dur = t1 - t0
            ja = len(re.findall(r"[ぁ-んァ-ヶ一-龥々ー]", text))
            if not (min_s <= dur <= max_s) or ja < 4 or ja / max(len(text), 1) < 0.7:
                continue
            if not (1.5 <= len(text) / dur <= 13) or np.mean([w[3] for w in s]) < 0.6:
                continue
            ch = []                          # 1文字ごとの時刻（あとで20文字以内に切り分けるため）
            for w in s:
                q = clean_text(w[2])
                d = (w[1] - w[0]) / max(1, len(q))
                ch += [(c, w[0] + i * d, w[0] + (i + 1) * d, i == 0) for i, c in enumerate(q)]
            res.append((t0, t1, text, ch))
    return res

def clean_text(t):
    return re.sub(r"[\s。、，．,.!！?？「」『』（）()…・♪]+", "", t)

# ---------------------------------------------------------------- 5. 文ごとの検査と書き出し
def smooth(x, k=5):
    return np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, "valid")

def envelope(wav, n):
    """母音の開きが出やすい 500-2500Hz の音量を、映像と同じ25fpsで出す"""
    from scipy.signal import butter, sosfiltfilt
    hop = SR // FPS
    x = np.pad(wav, (0, max(0, n * hop - len(wav))))[: n * hop]
    x = sosfiltfilt(butter(4, [500, 2500], "band", fs=SR, output="sos"), x).reshape(n, hop)
    return np.log(np.sqrt((x ** 2).mean(1)) + 1e-3)

def sync_curve(mouth, env, lags=range(-15, 16)):
    """口の開きと音量の相関を、ずらし幅（フレーム）ごとに出す。ゆっくりした変化は引いておく"""
    a, b = [smooth(np.asarray(v), 3) - smooth(np.asarray(v), 15) for v in (mouth, env)]
    out = []
    for L in lags:
        x, y = (a[L:], b[: len(b) - L]) if L >= 0 else (a[:L], b[-L:])
        out.append(0.0 if x.std() < 1e-6 or y.std() < 1e-6 else float(np.corrcoef(x, y)[0, 1]))
    return np.array(out)

def inspect(frames, faces, min_px):
    """全フレームで正面の1人だけが映り、途中で切り替わらないかを調べる。だめなら理由を返す"""
    mesh, ms = faces.tracker(), []
    try:
        for fr in frames:
            fs = faces.faces(mesh, fr)
            ms.append(fs[0] if len(fs) == 1 else (None if not fs else "many"))
    finally:
        mesh.close()
    n = len(ms)
    if sum(m == "many" for m in ms) > 0.05 * n:
        return None, "複数人"
    good = [i for i, m in enumerate(ms) if isinstance(m, dict)]
    if len(good) < 0.95 * n:
        return None, "顔が途切れる"
    tr = {k: np.interp(range(n), good, [ms[i][k] for i in good]) for k in ms[good[0]]}
    size = np.median(tr["size"])
    if size < min_px:
        return None, "顔が小さい"
    if np.mean((tr["turn"] > TURN) & (tr["turn"] < 1 - TURN)) < 0.9:
        return None, "横向き"
    jump = np.hypot(np.diff(tr["cx"]), np.diff(tr["cy"])) / size
    if jump.max(initial=0) > 0.25 or (np.abs(np.diff(tr["size"])) / size).max(initial=0) > 0.25:
        return None, "場面が切り替わる"
    if has_cut(frames, tr, size):
        return None, "場面が切り替わる"
    if tr["mouth"].std() < 0.004:
        return None, "口が動いていない"
    return tr, None

def has_cut(frames, tr, size):
    """顔の位置が同じまま別の映像に切り替わる編集点を、顔まわりの明るさの急変で見つける"""
    prev, d = None, []
    for i, fr in enumerate(frames):
        x, y, r = tr["cx"][i], tr["cy"][i], size * 0.8
        c = fr[max(0, int(y - r)):int(y + r), max(0, int(x - r)):int(x + r)]
        c = cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev is not None:
            d.append(float(np.abs(c - prev).mean()))
        prev = c
    # 編集点は1フレームだけ跳ねる。首を大きく振ったときは前後のフレームも高いので区別できる
    d = np.pad(d, 2, mode="edge")
    around = np.maximum.reduce([d[:-4], d[1:-3], d[3:-1], d[4:]])
    return bool(((d[2:-2] > 12) & (d[2:-2] > 2.5 * around)).any())

def write_clip(frames, tr, wav, base, side=320):
    """顔の周りを正方形で切り出し、音声付き mp4 と txt にする"""
    k = 2 * (min(13, len(frames)) // 2) - 1
    cx, cy = smooth(tr["cx"], max(k, 1)), smooth(tr["cy"], max(k, 1))
    half = float(np.median(tr["size"])) * 0.95
    tmp_v, tmp_a = base.with_suffix(".raw.mp4"), base.with_suffix(".wav")
    p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                          "-s", f"{side}x{side}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                          "-crf", "18", "-pix_fmt", "yuv420p", str(tmp_v)], stdin=subprocess.PIPE)
    s = side / (2 * half)
    for i, fr in enumerate(frames):
        M = np.float32([[s, 0, side / 2 - s * cx[i]], [0, s, side / 2 - s * cy[i]]])
        p.stdin.write(cv2.warpAffine(fr, M, (side, side), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
                                     borderValue=(110, 110, 110)).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("動画の書き出しに失敗")
    from scipy.io import wavfile
    wavfile.write(tmp_a, SR, (np.clip(wav, -1, 1) * 32767).astype(np.int16))
    out = base.with_suffix(".mp4")
    run(["ffmpeg", "-y", "-v", "error", "-i", str(tmp_v), "-i", str(tmp_a), "-c:v", "copy",
         "-c:a", "aac", "-b:a", "96k", str(out)])
    tmp_v.unlink()
    tmp_a.unlink()
    return out

def process(item, cfg, faces, asr, work, budget_sec):
    """動画1本を処理して (書き出したクリップ, 記録) を返す"""
    src = Path(item["path"]) if "path" in item else download(item["url"], work)
    video, audio = normalise(src, work, cfg["scan_minutes"])
    video = without_signer(video, faces, work)
    rate = quick_check(video, faces, cfg["min_face_px"])
    if rate < 0.3:
        return [], {"status": "skip", "why": f"正面で1人だけ映る場面が少ない ({rate:.0%})"}
    wav = read_wav(audio)
    sents = make_sentences(asr().words(wav))
    if not sents:
        return [], {"status": "skip", "why": "日本語の文を取れない"}

    cap, pos, picked, why, curves, got = cv2.VideoCapture(str(video)), 0, [], {}, [], 0.0
    for t0, t1, text, ch in sents:
        if got >= budget_sec:
            break
        a, b = max(0, int((t0 - 0.12) * FPS)), int(np.ceil((t1 + 0.12) * FPS))
        if a < pos:                      # 前の文と余白が重なったぶん戻る
            cap.set(cv2.CAP_PROP_POS_FRAMES, a)
            pos = a
        while pos < a and cap.grab():
            pos += 1
        frames = []
        while pos < b:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
            pos += 1
        if len(frames) < FPS:
            continue
        tr, bad = inspect(frames, faces, cfg["min_face_px"])
        if bad:
            why[bad] = why.get(bad, 0) + 1
            continue
        hop = SR // FPS
        w = wav[a * hop:(a + len(frames)) * hop]
        curves.append((len(frames), sync_curve(tr["mouth"], envelope(w, len(frames)))))
        base = work / f"{item['key']}_{len(picked):03d}"
        picked.append({"file": write_clip(frames, tr, w, base), "text": text, "sec": len(frames) / FPS,
                       "start": a / FPS, "chars": [(c, round(x - a / FPS, 3), round(y - a / FPS, 3), h) for c, x, y, h in ch]})
        got += len(frames) / FPS
    cap.release()
    rec = {"rejected": why}
    if not picked:
        return [], {"status": "skip", "why": "条件に合う文がない", **rec}
    # ナレーションや吹き替えの動画を落とす: 動画全体で平均した相関が、ずれ0付近で山になること。
    # 短い動画ほど偶然で高く出るので、基準を上げる
    curve = np.average([c for _, c in curves], axis=0, weights=[n for n, _ in curves])
    near = float(curve[11:20].max())     # -4..+4 フレーム
    need = max(cfg["min_sync"], 2.2 / np.sqrt(sum(n for n, _ in curves) / 5))
    rec["sync"] = round(near, 3)
    if "url" in item and (near < need or not 11 <= int(curve.argmax()) < 20):
        return [], {"status": "skip", "why": f"口と音声が合わない ({near:.2f})", **rec}
    return picked, {"status": "ok", **rec}

# ---------------------------------------------------------------- MultiVSRの一覧で狙い撃ちする
# 一覧には「どの動画の、何コマ目から何コマ、顔はどこ、何と言っているか」が入っている。
# val / test の動画は元モデルの学習に使われていないので、実力を測る確認用にする
HF = "https://huggingface.co/datasets/sindhuhegde/multivsr/resolve/main/"

# ---------------------------------------------------------------- 実行
def main(cfg):
    cfg = {**DEFAULTS, **cfg}
    out, state, work = Path(cfg["out_dir"]), Path(cfg["state_dir"]), Path(cfg["work_dir"])
    for d in (out, state, work, Path(cfg["inbox_dir"])):
        d.mkdir(parents=True, exist_ok=True)
    (state / "blocked").unlink(missing_ok=True)
    done_file, clips_file = state / "done.jsonl", state / "clips.csv"
    done = set()
    if done_file.exists():
        done = {json.loads(l)["key"] for l in done_file.read_text().splitlines() if l.strip()}
    if not clips_file.exists():
        clips_file.write_text("file,text,sec,source,start_sec\n", encoding="utf-8")
    with open(clips_file, encoding="utf-8") as f:
        have = sum(float(r["sec"]) for r in csv.DictReader(f)
                   if (out / r["file"]).exists())          # 消したクリップは数えない
    goal = cfg["target_minutes"] * 60
    log(f"いま {have/60:.1f}分 / 目標 {cfg['target_minutes']}分")

    global TURN
    TURN = cfg["turn"]
    faces, model, blocked = Faces(), [], False

    def asr():
        if not model:
            model.append(Whisper(cfg["whisper_model"]))
        return model[0]

    held_sec, held_goal = 0.0, min(15.0, max(6.0, cfg["target_minutes"] / 8)) * 60
    if clips_file.exists() and (state / "heldout.txt").exists():
        H = set((state / "heldout.txt").read_text(encoding="utf-8").split())
        with open(clips_file, encoding="utf-8") as f:
            held_sec = sum(float(r["sec"]) for r in csv.DictReader(f) if r["source"] in H and (out / r["file"]).exists())

    def keep(item, name, clips, rec):
        nonlocal have, held_sec
        for c in clips:
            shutil.move(str(c["file"]), out / c["file"].name)
            (out / c["file"].name).with_suffix(".txt").write_text(c["text"], encoding="utf-8")
            if c.get("chars"):
                (out / c["file"].name).with_suffix(".json").write_text(json.dumps(c["chars"], ensure_ascii=False), encoding="utf-8")
            with open(clips_file, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([c["file"].name, c["text"], round(c["sec"], 2), name, round(c["start"], 2)])
            have += c["sec"]
            held_sec += c["sec"] if item.get("held") else 0
        done.add(item["key"])
        with open(done_file, "a", encoding="utf-8") as f:
            f.write(json.dumps({"key": item["key"], "source": name, "clips": len(clips), **rec}, ensure_ascii=False) + "\n")
        log(f"[{have/60:5.1f}分] {name}  " + (f"{len(clips)}文 採用{'（確認用）' if item.get('held') else ''}" if clips else f"見送り: {rec.get('why')}"))

    if cfg["use_multivsr"] and have < goal:
        tmp = work / "job"
        try:
            items = list_items(cfg, done, state)
            def wanted():
                for it in items:
                    if have >= goal: return
                    if it["held"] and held_sec >= held_goal: continue
                    yield it
            for item, src, err in fetch_ahead(wanted(), work, cfg["sleep_sec"]):
                if item is None: raise err
                if isinstance(err, Blocked):
                    blocked = True; (state / "blocked").write_text("1"); log(f"YouTubeがこの環境からの取得を断っています。\n  {err}"); break
                shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
                try: clips, rec = cut_clips(item, src, faces, tmp) if src else ([], {"status": "error", "why": str(err)[-160:]})
                except Exception as e: clips, rec = [], {"status": "error", "why": str(e)[-200:]}
                keep(item, item["url"], clips, rec)
                if have >= goal: break
        except Exception as e:
            log(f"一覧での収集を続けられません: {type(e).__name__} {str(e)[:300]}")
        cfg = {**cfg, "use_multivsr": not (state / "multivsr_ja.pkl").exists()}      # 一覧が使えなければ、これまでの探し方に戻す

    for item in list_sources(cfg):
        if have >= goal:
            break
        if item["key"] in done or (blocked and item["key"].startswith("yt_")):
            continue
        tmp = work / "job"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        name = item.get("url") or Path(item["path"]).name
        try:
            clips, rec = process(item, cfg, faces, asr, tmp,
                                 min(cfg["max_minutes_per_video"] * 60, goal - have))
        except Blocked as e:
            blocked = True; (state / "blocked").write_text("1")
            log(f"YouTubeがこの環境からの取得を断っています。YouTubeの残りは飛ばします。\n  {e}")
            continue
        except Exception as e:
            clips, rec = [], {"status": "error", "why": str(e)[-200:]}
        keep(item, name, clips, rec)
        if "url" in item:
            time.sleep(cfg["sleep_sec"])
    shutil.rmtree(work / "job", ignore_errors=True)
    log(f"終了: 合計 {have/60:.1f}分 -> {out}")

if __name__ == "__main__":
    main(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))