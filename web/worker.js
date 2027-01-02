// 口の映像（96×96、25fps）→ 日本語。すべてこの端末の中で計算する
const PICK = new URLSearchParams(self.location.search).get("m") || "std", BIG = PICK !== "std", AT = { std: "m/", mid: "c/", big: "b/" }[PICK], KEEP = { std: "kuchipaku-", mid: "sushipack-mid-", big: "sushipack-big-" }[PICK];      // m/ = トロ、c/ = 中トロ（大トロを4ビットにしたもの）、b/ = 大トロ
let LAYERS = 12, HEADS = 12, DIM = 64, FEAT = 512, LONG = 85;
const SIZE = BIG ? 88 * 88 : 96 * 96 * 3, BATCH = 8;
let count = 0, ort, S = {}, meta, tokens, ban, gpu = false, keepUsual = null;
const post = (type, x = {}) => postMessage({ type, ...x });

async function load() {
  const m = await fetch(AT + "meta.json", { cache: "no-cache" }).catch(() => null);
  if (!m || !m.ok) return post("nomodel");
  meta = await m.json();
  if (BIG) { [LAYERS, , , HEADS, , DIM] = meta.shape; FEAT = meta.feat; LONG = 150; }
  const cache = self.caches ? await caches.open(KEEP + meta.version).catch(() => null) : null;
  if (cache) for (const k of await caches.keys()) if (k.startsWith(KEEP) && !k.endsWith(meta.version)) caches.delete(k);
  const total = Object.values(meta.files).reduce((a, f) => a + f.bytes, 0); let got = 0;
  const read = async name => {
    const f = meta.files[name], out = new Uint8Array(f.bytes); let at = 0;
    for (const p of f.parts) {
      const url = `${AT}${p}?v=${meta.version}`;
      let r = cache && await cache.match(url), fresh = !r;
      if (fresh) { r = await fetch(url); if (!r.ok) throw new Error(`${p}: ${r.status}`); }
      const from = at, rd = r.body.getReader();
      for (;;) { const { done, value } = await rd.read(); if (done) break; out.set(value, at); at += value.length; got += value.length; post("load", { got, total }); }
      if (fresh && cache) await cache.put(url, new Response(out.slice(from, at))).catch(() => {});   // 保存できない端末では毎回読み込む
    }
    return out;
  };
  tokens = JSON.parse(new TextDecoder().decode(await read("tokens"))).map(b => Uint8Array.from(atob(b), c => c.charCodeAt(0)));
  ban = new Uint8Array(meta.vocab || 51865).fill(1); ban[meta.eot] = 0;        // 日本語の文に出ない文字（ハングルなど）は選ばない
  tokens.forEach((b, i) => {
    const t = new TextDecoder().decode(b).replace(/\uFFFD/g, "");
    if (i === meta.eot) return;
    ban[i] = !t && BIG || !/^[\u3040-\u30ff\u4e00-\u9fff々〆a-zA-Z0-9 ]*$/.test(t) || b.some(c => c >= 0xc0 && (c < 0xe3 || c > 0xe9)) ? 1 : 0;
  });
  gpu = !!(self.navigator.gpu && await navigator.gpu.requestAdapter().catch(() => null));
  ort = await import(gpu ? "./lib/ort.webgpu.min.mjs" : "./lib/ort.wasm.min.mjs");
  ort.env.wasm.wasmPaths = new URL("./lib/", self.location).href;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  ort.env.logLevel = "error";
  const make = (b, ep) => ort.InferenceSession.create(b, { executionProviders: ep, enableMemPattern: false });
  const v = await read("visual");
  if (gpu) try {                                             // GPUの答えが合わない端末ではCPUで計算する
    S.visual = await make(v, ["webgpu"]);
    const f = await see(testFrames(), BATCH), e = Math.max(...f.map((x, i) => Math.abs(x - meta.test[i])));
    if (!(e < 0.02 * Math.max(...meta.test.map(Math.abs)))) throw new Error("gpu mismatch " + e);
  } catch (e) { console.warn(e); gpu = false; S.visual = null; }
  if (!S.visual) S.visual = await make(v, ["wasm"]);
  S.encoder = await make(await read("encoder"), ["wasm"]);
  S.decoder = await make(await read("decoder"), ["wasm"]);
  await store(read).catch(e => console.warn(e));
  if (keepUsual && keepUsual.version === meta.version) for (const [k, v] of keepUsual.map) usual.has(k) || usual.set(k, v);
  if (chars) gather();
  if (!BIG) await said("readonly", s => s.getAll()).then(a => { samples = a; post("known", { n: a.length }); setTimeout(recall, 800); }).catch(e => console.warn(e));
  post("ready", { gpu, threads: ort.env.wasm.numThreads, framing: meta.framing, frame: meta.frame });
}
const testFrames = () => Float32Array.from({ length: BATCH * 5 * SIZE }, (_, i) => (i * 37 % 256) / 255);
async function see(x, n) {
  const r = await S.visual.run({ frames: new ort.Tensor("float32", x, BIG ? [n, 5, 88, 88] : [n, 15, 96, 96]) });
  return r.feats.data.slice();
}

// ---- 撮りながら少しずつ特徴量にしておく ----
let job = null, chain = Promise.resolve();
const zero = new Float32Array(SIZE);
async function pump(j, end) {
  const n = j.frames.length;
  while (!j.dead && j.done < n && (end || j.done + BATCH + 2 <= n)) {
    const c = Math.min(BATCH, n - j.done), x = new Float32Array(BATCH * 5 * SIZE);
    for (let b = 0; b < c; b++) for (let k = 0; k < 5; k++) x.set(j.frames[j.done + b + k - 2] || zero, (b * 5 + k) * SIZE);
    for (let b = 0; b < c; b++) j.move.push(motion(j.frames[j.done + b - 1], j.frames[j.done + b]));
    const f = await see(x, BATCH);
    j.feats.push(f.subarray(0, c * FEAT)); j.done += c;
    for (let i = 0; i < j.done - 2; i++) j.frames[i] = null;
    if (end) post("progress", { done: j.done, total: n });
  }
}
function motion(a, b) {                       // 口のあたりの動きの大きさ
  if (!a || !b) return 0; let s = 0;
  if (BIG) { for (let y = 20; y < 78; y += 2) for (let x = 16; x < 72; x += 2) s += Math.abs(a[y * 88 + x] - b[y * 88 + x]); return s; }
  for (let y = 30; y < 74; y += 2) for (let x = 24; x < 72; x += 2) s += Math.abs(a[(y * 96 + x) * 3 + 1] - b[(y * 96 + x) * 3 + 1]);
  return s;
}
const RULE = { a: .85, min: 10 };              // よく使う文の選び方。a = 出やすさを引く強さ、min = これより合えば先頭に出す
const MIN = 30;                     // モデルが一度に読めるのは20文字くらいまで。長いときは口が止まったところで区切る
function pieces(move) {
  const n = move.length, v = move.map((_, i) => { let s = 0; for (let k = -3; k <= 3; k++) s += move[Math.min(n - 1, Math.max(0, i + k))]; return s; });
  const out = []; let a = 0;
  while (n - a > LONG) {
    const hi = Math.min(a + LONG - 5, n - MIN); let c = a + MIN;
    for (let i = a + MIN; i <= hi; i++) if (v[i] * (1 - .25 * (i - a) / LONG) < v[c] * (1 - .25 * (c - a) / LONG)) c = i;
    out.push([a, c]); a = c;
  }
  out.push([a, n]); return out;
}
async function finish(j) {
  await pump(j, true); if (j.dead) return;
  const f = new Float32Array(j.done * FEAT); let at = 0;
  for (const p of j.feats) { f.set(p, at); at += p.length; }
  const cuts = j.whole ? [[0, j.done]] : pieces(j.move), got = [];
  for (const [a, b] of cuts) {
    const u = Math.max(0, a - 2), w = Math.min(j.done, b + 2);
    const cross = (await S.encoder.run({ feats: new ort.Tensor("float32", f.slice(u * FEAT, w * FEAT), [1, w - u, FEAT]) })).cross;
    const g = await beam(cross, j.beam || 5, j.max || 20 + Math.ceil((w - u) / 25 * 20)); got.push(g);
    if (j.dead) return;
    post("part", { text: got.map(g => g.texts[0] || "").join("") });                    // 先に自由に読んだ文を出しておき、そのあと一覧と比べる
    const near = await match(cross); if (j.dead) return;
    if (near.length) {                         // 口の動きに十分合う文があれば先頭に、そうでなければほかの候補の中に入れる
      const p = near.slice(0, 3).map(x => x.text), sure = near[0].fit > RULE.min; g.near = near;
      g.texts = [...new Set(sure ? [p[0], ...g.texts.slice(0, 1), ...p.slice(1), ...g.texts.slice(1)] : [...g.texts.slice(0, 1), ...p, ...g.texts.slice(1)])];
    }
    if (cuts.length > 1) post("part", { text: got.map(g => g.texts[0] || "").join("") });
  }
  const top = got.map(g => g.texts[0] || ""), texts = [top.join("")];      // ほかの候補は、1か所だけ入れかえたもの
  for (let k = 1; k < 7 && texts.length < 7; k++) for (let i = got.length - 1; i >= 0 && texts.length < 7; i--) if (got[i].texts[k]) { const t = top.map((x, q) => q === i ? got[i].texts[k] : x).join(""); if (!texts.includes(t)) texts.push(t); }
  j.over = true; setTimeout(weigh, 500); setTimeout(recall, 600);
  if (cuts.length === 1 && !BIG) { const [a, b] = cuts[0]; recent.set(j.id, f.slice(Math.max(0, a - 2) * 512, Math.min(j.done, b + 2) * 512)); if (recent.size > 20) recent.delete(recent.keys().next().value); }
  post("result", { id: cuts.length === 1 ? j.id : null, texts: texts.filter(Boolean), ids: got.flatMap(g => g.ids), cuts, feats: j.debug ? f : null, near: j.debug ? got.map(g => ({ raw: g.raw, near: g.near })) : null, ms: performance.now() - j.t0 });
}
const empty = () => new ort.Tensor("float32", new Float32Array(0), [LAYERS, 2, 1, HEADS, 0, DIM]);
function follow(present, live) {               // 残した候補のぶんだけ、途中の計算を引きつぐ
  const d = present.dims, P = d[4], n = HEADS * P * DIM, src = present.data, dst = new Float32Array(LAYERS * 2 * live.length * n);
  for (let l = 0; l < LAYERS * 2; l++) live.forEach((t, j) => { const a = (l * d[2] + t.b) * n; dst.set(src.subarray(a, a + n), (l * live.length + j) * n); });
  return new ort.Tensor("float32", dst, [LAYERS, 2, live.length, HEADS, P, DIM]);
}
async function beam(cross, B, max) {
  let past = empty();
  let ids = new ort.Tensor("int64", BigInt64Array.from(meta.prompt, BigInt), [1, meta.prompt.length]);
  let live = [{ s: 0, q: [] }], done = [];
  for (let step = 0; step < max; step++) {
    const o = await S.decoder.run({ ids, past, cross }), V = o.logp.dims[1], L = o.logp.data, top = [];
    for (let b = 0; b < live.length; b++) for (let i = 0, base = b * V; i < V; i++) {
      if (ban[i]) continue;
      const s = live[b].s + L[base + i];
      if (top.length < B || s > top[top.length - 1].s) { let p = top.length; while (p && top[p - 1].s < s) p--; top.splice(p, 0, { s, b, i }); if (top.length > B) top.pop(); }
    }
    const pen = (step + 6) / 6, last = step === max - 1;
    live = top.map(t => ({ s: t.s, b: t.b, i: t.i, q: [...live[t.b].q, t.i] }));
    for (const t of live) if (t.i === meta.eot || last) done.push({ s: t.s / pen, raw: t.s, q: t.q });
    if (live[0].i === meta.eot || last) break;
    past = follow(o.present, live);
    ids = new ort.Tensor("int64", BigInt64Array.from(live, t => BigInt(t.i)), [live.length, 1]);
  }
  done.sort((a, b) => b.s - a.s);
  const texts = [];
  for (const d of done) { const t = text(d.q); if (t && !texts.includes(t)) texts.push(t); }
  return { texts: texts.slice(0, 4), ids: done[0] ? done[0].q : [], raw: Math.max(...done.map(d => d.raw)) };
}

// ---- よく使う文: 一覧の中の文だけを読んで、口の動きに合う順に並べる ----
// 一覧は3段: 自分の文（足した文・コピーした文）、だれでもよく使う文、組み合わせで作った文。上の段ほど選ばれやすくする
const WIDE = [96, 96, 64, 64, 48, 48, 32, 32, 24], GAP = 18, TIER = [0, -2.7, -5.5];      // 1歩ごとに残す数 / 1番との差の上限 / 段ごとの点
let chars, tree, list = [], mine = [], stock = [], usual = new Map(), base = [], each = 0;      // usual = 口の動きと関係ない、文そのものの出やすさ。これを引かないと、短い文やありがちな文ばかり選ばれる
const plain = t => t.normalize("NFKC").toLowerCase().replace(/[^\u3041-\u3096\u30a1-\u30fc\u4e00-\u9fff々〆a-z0-9]/g, "");
function phrase(text, tier) {
  const c = [...plain(text)]; if (!c.length || c.length > 24 || c.some(x => !chars.one[x])) return null;
  return { text, tier, key: c.join(""), size: c.length, ids: c.flatMap((x, k) => k ? chars.sp[x] || [220, ...chars.one[x]] : chars.one[x]) };
}
const table = async () => { chars ||= await (await fetch("lib/chars.json")).json(); };
async function plant(texts) { await table(); mine = texts.map(t => phrase(t, 0)).filter(Boolean); gather(); }
async function store(read) {                   // はじめから入っている文と、その出やすさ（モデルを作るときに計算ずみ）
  if (!meta.files.phrases) return; await table();
  const u = new Int16Array((await read("usual")).slice().buffer), rows = new TextDecoder().decode(await read("phrases")).trim().split("\n\n"); let at = 0;
  rows.forEach((g, tier) => { for (const t of g.split("\n")) { const p = phrase(t, tier + 1); usual.set(p.key, Array.from(u.subarray(at, at += p.ids.length + 1), x => x / 50)); stock.push(p); } });
  if (at !== u.length) { console.warn("phrases", at, u.length); stock = []; usual.clear(); }
}
function gather() {
  const seen = new Set(); list = [...mine, ...stock].filter(p => !seen.has(p.key) && seen.add(p.key));
  const known = list.filter(p => usual.has(p.key)); each = known.length ? known.reduce((a, p) => a + usual.get(p.key).at(-1), 0) / known.reduce((a, p) => a + p.size, 0) : 0;
  tree = list.length && !BIG ? grow(list) : null;                  // 大型モデルは、自由に読むだけ if (S.decoder) weigh();
}
function grow(items) {                         // 文の一覧 → 同じ書き出しをまとめた木。u = そこまでの出やすさ、g = その先にある文の段の点
  const root = { kids: new Map() };
  for (const p of items) {
    let n = root; const c = p.ids.length / p.size, w = usual.get(p.key), g = TIER[p.tier];
    p.ids.forEach((i, k) => { if (!n.kids.has(i)) n.kids.set(i, { kids: new Map(), at: (k + 1) / c, u: null, g }); n = n.kids.get(i); if (w) n.u = w[k]; if (g > n.g) n.g = g; }); n.p = p;
  }
  return root;
}
async function choose(cross, tree, wide, gap) {   // → [{ p: 文, s: 合い具合（対数）, path: 1文字ずつの途中経過 }]。見込みのない書き出しは途中でやめる
  let past = empty(), ids = new ort.Tensor("int64", BigInt64Array.from(meta.prompt, BigInt), [1, meta.prompt.length]), live = [{ s: 0, n: tree, path: [] }]; const done = [];
  for (let step = 0; ; step++) {
    const o = await S.decoder.run({ ids, past, cross }), V = o.logp.dims[1], L = o.logp.data, next = [];
    live.forEach((t, b) => {
      if (t.n.p) { const s = t.s + L[b * V + meta.eot]; done.push({ p: t.n.p, s, path: [...t.path, s] }); }
      for (const [i, n] of t.n.kids) { const s = t.s + L[b * V + i]; next.push({ s, v: s - RULE.a * (n.u ?? each * n.at) + n.g, n, i, b, path: [...t.path, s] }); }
    });
    if (!next.length) break;
    live = next.sort((a, b) => b.v - a.v).slice(0, wide ? wide[Math.min(step, wide.length - 1)] : next.length).filter((t, i, a) => t.v > a[0].v - gap); past = follow(o.present, live);
    ids = new ort.Tensor("int64", BigInt64Array.from(live, t => BigInt(t.i)), [live.length, 1]);
  }
  return done;
}
let todo = null;
function weigh() {                             // 空いているときに、文の出やすさを少しずつ計算しておく（関係ない口の動きで読んだときの平均）
  if (!meta.base || !meta.base.length) return;
  chain = chain.then(async () => {
    if (job && !job.over) return;                                                     // 撮っているあいだは休む。終わったらまた始める
    if (!todo) { const p = list.filter(p => !usual.has(p.key)).slice(0, 10); if (!p.length) return; todo = { items: p, tree: grow(p), sum: new Map(), n: 0 }; }
    const t = todo, b = meta.base[t.n]; base[t.n] ||= (await S.encoder.run({ feats: new ort.Tensor("float32", Float32Array.from(new Int16Array(Uint8Array.from(atob(b.f), c => c.charCodeAt(0)).buffer), x => x * b.k), [1, atob(b.f).length / 1024, 512]) })).cross;
    for (const d of await choose(base[t.n], t.tree, null, 1e9)) t.sum.set(d.p.key, d.path.map((x, i) => (t.sum.get(d.p.key)?.[i] || 0) + x / meta.base.length));
    if (++t.n === meta.base.length) {
      for (const [k, v] of t.sum) usual.set(k, v.map((x, i) => +(x - (meta.shift ? meta.shift[Math.min(i, meta.shift.length - 1)] : 0)).toFixed(2)));      // はじめから入っている文の出やすさ（学習前のモデル）に合わせる
      todo = null; gather(); post("usual", { version: meta.version, map: mine.filter(p => usual.has(p.key)).map(p => [p.key, usual.get(p.key)]) }); return;
    }
    setTimeout(weigh, 30);
  }).catch(e => console.warn(e));
}
async function match(cross) {                  // 一覧の文を、口の動きに合う順に。fit = 合い具合
  if (!tree) return [];
  const got = (await choose(cross, tree, WIDE, GAP)).map(d => ({ text: d.p.text, key: d.p.key, tier: d.p.tier, s: d.s, fit: d.s - RULE.a * (usual.get(d.p.key)?.at(-1) ?? each * d.p.size) + TIER[d.p.tier] }));
  alike(cross, got); return got.sort((a, b) => b.fit - a.fit);
}

// ---- この人の口の見本: コピーした文の口の動きを覚えておき、次に同じ文を言ったときに直接くらべる。この端末の中だけに残す ----
const ME = { line: .6, w: 10, least: 8, max: 300, each: 5 };      // line = これより似ていれば点を足す、w = 足す強さ、least = これだけ覚えるまでは使わない
let db = null, samples = []; const recent = new Map();             // recent = 録ったばかりの口の動き（番号 → 特徴）
const said = async (mode, f) => {
  db ||= new Promise((ok, ng) => { const q = indexedDB.open("kuchipaku", 1); q.onupgradeneeded = () => q.result.createObjectStore("said", { keyPath: "id", autoIncrement: true }); q.onsuccess = () => ok(q.result); q.onerror = () => ng(q.error); });
  const q = f((await db).transaction("said", mode).objectStore("said")); return new Promise((ok, ng) => { q.onsuccess = () => ok(q.result); q.onerror = () => ng(q.error); });
};
function sight(cross) {                        // 口の動き → 1コマ768個の数字（読み取り部分の1段目が見ているもの）
  const [, , , H, T, D] = cross.dims, at = SIDE * H * T * D, v = new Float32Array(T * H * D);
  for (let h = 0; h < H; h++) for (let t = 0; t < T; t++) v.set(cross.data.subarray(at + (h * T + t) * D, at + (h * T + t + 1) * D), t * H * D + h * D);
  return v;
}
const SIDE = 0, N = 768;                      // 0 = 注意の鍵（K）、1 = 値（V）。Kのほうが当たりが良かった
async function seen(p) { p.v ||= sight((await S.encoder.run({ feats: new ort.Tensor("float32", Float32Array.from(p.f, x => x * p.k), [1, p.f.length / 512, 512]) })).cross); }
function recall() {                            // 空いているときに、覚えた口の動きを使える形にしておく
  chain = chain.then(async () => { const p = samples.find(p => !p.v); if (!p || job && !job.over) return; await seen(p); setTimeout(recall, 30); }).catch(e => console.warn(e));
}
async function remember(pairs) {
  for (const { id, text } of pairs) {
    const f = recent.get(id), key = plain(text); recent.delete(id); if (!f || key.length < 2 || key.length > 24) continue;
    let top = 0; for (const x of f) top = Math.max(top, Math.abs(x));
    const p = { key, text, k: top / 32767, f: Int16Array.from(f, x => Math.round(x / top * 32767)), at: Date.now() }; p.id = await said("readwrite", s => s.add(p)); samples.push(p); await seen(p);
    const same = samples.filter(q => q.key === key), old = [...same.slice(0, Math.max(0, same.length - ME.each)), ...samples.slice(0, Math.max(0, samples.length - ME.max))];
    for (const q of new Set(old)) { samples.splice(samples.indexOf(q), 1); await said("readwrite", s => s.delete(q.id)); }
  }
  post("known", { n: samples.length });
}
function alike(cross, got) {                   // 覚えた口の動きと似ているぶん、点を足す
  const on = samples.filter(p => p.v); if (on.length < ME.least || !got.length) return;
  const now = sight(cross), mean = new Float32Array(N); let c = 0;
  for (const v of [now, ...on.map(p => p.v)]) { for (let i = 0; i < v.length; i++) mean[i % N] += v[i]; c += v.length / N; }
  for (let i = 0; i < N; i++) mean[i] /= c;
  const unit = v => { const o = new Float32Array(v.length); for (let a = 0; a < v.length; a += N) { let n = 0; for (let i = 0; i < N; i++) { const x = v[a + i] - mean[i]; o[a + i] = x; n += x * x; } n = Math.sqrt(n) || 1; for (let i = 0; i < N; i++) o[a + i] /= n; } return o; };
  const q = unit(now), by = new Map(); for (const p of on) by.has(p.key) ? by.get(p.key).push(p) : by.set(p.key, [p]);
  for (const d of got) { const near = by.get(d.key); if (!near) continue; d.far = Math.min(...near.map(p => warp(q, unit(p.v)))); d.fit += ME.w * Math.max(0, ME.line - d.far); }
}
function warp(a, b) {                          // 時間の伸び縮みを許した距離（0 = 同じ）
  const n = a.length / N, m = b.length / N; let P = new Float64Array(m + 1).fill(1e9), R; P[0] = 0;
  for (let i = 0; i < n; i++) {
    R = new Float64Array(m + 1).fill(1e9);
    for (let j = 0; j < m; j++) { let d = 1; for (let k = 0, x = i * N, y = j * N; k < N; k++) d -= a[x + k] * b[y + k]; R[j + 1] = Math.min(P[j] + 2 * d, P[j + 1] + d, R[j] + d); }
    P = R;
  }
  return P[m] / (n + m);
}
function text(q) {
  const bytes = q.filter(i => i < tokens.length).flatMap(i => [...tokens[i]]);
  return new TextDecoder().decode(new Uint8Array(bytes)).replace(/[\uFFFD\s]+/g, "");      // 元モデルは1文字ずつ空白で区切って書くので、つなげる
}

onmessage = ({ data: m }) => {
  const run = f => chain = chain.then(f).catch(e => { console.error(e); post("error", { message: String(e && e.message || e) }); });
  if (m.type === "load") run(load);
  if (m.type === "list") { if (m.usual) keepUsual = m.usual; run(() => plant(m.texts).catch(e => console.warn(e))); }
  if (m.type === "learn") run(() => remember(m.pairs).catch(e => console.warn(e)));
  if (m.type === "forget") run(async () => { samples = []; await said("readwrite", s => s.clear()).catch(e => console.warn(e)); post("known", { n: 0 }); });
  if (m.type === "start") { if (job) job.dead = true; job = { frames: [], feats: [], move: [], done: 0, t0: 0, id: ++count, ...m.opt }; }
  if (m.type === "frames" && job) { const j = job; for (const f of m.frames) j.frames.push(f); if (S.decoder && !BIG) run(() => pump(j)); }      // 大型モデルは重いので、撮り終わってから計算する（撮影中に計算すると、スマホのカメラが止まる）
  if (m.type === "stop" && job) { const j = job; j.t0 = performance.now(); run(() => finish(j)); }
  if (m.type === "cancel" && job) { job.dead = true; job = null; setTimeout(weigh, 500); }
};
