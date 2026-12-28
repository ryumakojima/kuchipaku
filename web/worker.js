// 口の映像（96×96、25fps）→ 日本語。すべてこの端末の中で計算する
const LAYERS = 12, HEADS = 12, DIM = 64, SIZE = 96 * 96 * 3, BATCH = 8;
let ort, S = {}, meta, tokens, ban, gpu = false;
const post = (type, x = {}) => postMessage({ type, ...x });

async function load() {
  const m = await fetch("m/meta.json", { cache: "no-cache" }).catch(() => null);
  if (!m || !m.ok) return post("nomodel");
  meta = await m.json();
  const cache = self.caches ? await caches.open("kuchipaku-" + meta.version).catch(() => null) : null;
  if (cache) for (const k of await caches.keys()) if (k.startsWith("kuchipaku-") && !k.endsWith(meta.version)) caches.delete(k);
  const total = Object.values(meta.files).reduce((a, f) => a + f.bytes, 0); let got = 0;
  const read = async name => {
    const f = meta.files[name], out = new Uint8Array(f.bytes); let at = 0;
    for (const p of f.parts) {
      const url = `m/${p}?v=${meta.version}`;
      let r = cache && await cache.match(url), fresh = !r;
      if (fresh) { r = await fetch(url); if (!r.ok) throw new Error(`${p}: ${r.status}`); }
      const from = at, rd = r.body.getReader();
      for (;;) { const { done, value } = await rd.read(); if (done) break; out.set(value, at); at += value.length; got += value.length; post("load", { got, total }); }
      if (fresh && cache) await cache.put(url, new Response(out.slice(from, at))).catch(() => {});   // 保存できない端末では毎回読み込む
    }
    return out;
  };
  tokens = JSON.parse(new TextDecoder().decode(await read("tokens"))).map(b => Uint8Array.from(atob(b), c => c.charCodeAt(0)));
  ban = new Uint8Array(51865).fill(1); ban[meta.eot] = 0;        // 日本語の文に出ない文字（ハングルなど）は選ばない
  tokens.forEach((b, i) => {
    const t = new TextDecoder().decode(b).replace(/\uFFFD/g, "");
    ban[i] = !/^[\u3040-\u30ff\u4e00-\u9fff々〆a-zA-Z0-9 ]*$/.test(t) || b.some(c => c >= 0xc0 && (c < 0xe3 || c > 0xe9)) ? 1 : 0;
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
  post("ready", { gpu, threads: ort.env.wasm.numThreads, framing: meta.framing });
}
const testFrames = () => Float32Array.from({ length: BATCH * 5 * SIZE }, (_, i) => (i * 37 % 256) / 255);
async function see(x, n) {
  const r = await S.visual.run({ frames: new ort.Tensor("float32", x, [n, 15, 96, 96]) });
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
    j.feats.push(f.subarray(0, c * 512)); j.done += c;
    for (let i = 0; i < j.done - 2; i++) j.frames[i] = null;
    if (end) post("progress", { done: j.done, total: n });
  }
}
function motion(a, b) {                       // 口のあたりの動きの大きさ
  if (!a || !b) return 0; let s = 0;
  for (let y = 30; y < 74; y += 2) for (let x = 24; x < 72; x += 2) s += Math.abs(a[(y * 96 + x) * 3 + 1] - b[(y * 96 + x) * 3 + 1]);
  return s;
}
const LONG = 85, MIN = 30;                     // モデルが一度に読めるのは20文字くらいまで。長いときは口が止まったところで区切る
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
  const f = new Float32Array(j.done * 512); let at = 0;
  for (const p of j.feats) { f.set(p, at); at += p.length; }
  const cuts = j.whole ? [[0, j.done]] : pieces(j.move), got = [];
  for (const [a, b] of cuts) {
    const u = Math.max(0, a - 2), w = Math.min(j.done, b + 2);
    const cross = (await S.encoder.run({ feats: new ort.Tensor("float32", f.slice(u * 512, w * 512), [1, w - u, 512]) })).cross;
    got.push(await beam(cross, j.beam || 5, j.max || 20 + Math.ceil((w - u) / 25 * 20)));
    if (j.dead) return;
    if (cuts.length > 1) post("part", { text: got.map(g => g.texts[0] || "").join("") });
  }
  const top = got.map(g => g.texts[0] || ""), texts = [top.join("")];      // ほかの候補は、1か所だけ入れかえたもの
  for (let k = 1; k < 4 && texts.length < 4; k++) for (let i = got.length - 1; i >= 0 && texts.length < 4; i--) if (got[i].texts[k]) { const t = top.map((x, q) => q === i ? got[i].texts[k] : x).join(""); if (!texts.includes(t)) texts.push(t); }
  post("result", { texts: texts.filter(Boolean), ids: got.flatMap(g => g.ids), cuts, feats: j.debug ? f : null, ms: performance.now() - j.t0 });
}
async function beam(cross, B, max) {
  let past = new ort.Tensor("float32", new Float32Array(0), [LAYERS, 2, 1, HEADS, 0, DIM]);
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
    for (const t of live) if (t.i === meta.eot || last) done.push({ s: t.s / pen, q: t.q });
    if (live[0].i === meta.eot || last) break;
    const d = o.present.dims, P = d[4], n = HEADS * P * DIM, src = o.present.data, dst = new Float32Array(LAYERS * 2 * live.length * n);
    for (let l = 0; l < LAYERS * 2; l++) live.forEach((t, j) => { const a = (l * d[2] + t.b) * n; dst.set(src.subarray(a, a + n), (l * live.length + j) * n); });
    past = new ort.Tensor("float32", dst, [LAYERS, 2, live.length, HEADS, P, DIM]);
    ids = new ort.Tensor("int64", BigInt64Array.from(live, t => BigInt(t.i)), [live.length, 1]);
  }
  done.sort((a, b) => b.s - a.s);
  const texts = [];
  for (const d of done) { const t = text(d.q); if (t && !texts.includes(t)) texts.push(t); }
  return { texts: texts.slice(0, 4), ids: done[0] ? done[0].q : [] };
}
function text(q) {
  const bytes = q.filter(i => i < tokens.length).flatMap(i => [...tokens[i]]);
  return new TextDecoder().decode(new Uint8Array(bytes)).replace(/[\uFFFD\s]+/g, "");      // 元モデルは1文字ずつ空白で区切って書くので、つなげる
}

onmessage = ({ data: m }) => {
  const run = f => chain = chain.then(f).catch(e => { console.error(e); post("error", { message: String(e && e.message || e) }); });
  if (m.type === "load") run(load);
  if (m.type === "start") { if (job) job.dead = true; job = { frames: [], feats: [], move: [], done: 0, t0: 0, ...m.opt }; }
  if (m.type === "frames" && job) { const j = job; for (const f of m.frames) j.frames.push(f); if (S.decoder) run(() => pump(j)); }
  if (m.type === "stop" && job) { const j = job; j.t0 = performance.now(); run(() => finish(j)); }
  if (m.type === "cancel" && job) { job.dead = true; job = null; }
};
