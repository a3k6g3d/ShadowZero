// STATUS 232 A/B: one long agent task through the REAL page code of ui.rs (run in a Node vm, browser objects stubbed) against a test server.
//   node ab_selfctx.js ARM TASK PORT OUT.jsonl      ARM = on | off (the "manage its own context" switch), TASK = A | B
// Chats are not saved (POST /v1/sessions answered here), the user's memory notes are left out (/v1/memory answered with none), tools are limited to
// read_file, recall, notes, finish and (on) collapse.  Prints and appends one JSON line: answers right, tokens, collapses, page breaks, wall time.
const fs = require('fs'), vm = require('vm');
const [arm, taskName, port, out] = process.argv.slice(2);
const BASE = `http://127.0.0.1:${port}`;
const R = 'J:/ShadowZero/';

const TASKS = {
  A: { files: ['crates/shadowzero-serve/src/memory.rs', 'crates/shadowzero-cuda/src/rambox.rs', 'crates/shadowzero-host/src/scheduler.rs',
      'crates/shadowzero-serve/src/webtools.rs', 'crates/shadowzero-serve/src/vision.rs', 'crates/shadowzero-host/src/router.rs', 'crates/shadowzero-serve/src/cpuinfo.rs',
      'crates/shadowzero-cuda/src/kvvmm.rs', 'crates/shadowzero-host/src/window.rs', 'crates/shadowzero-model/src/json.rs'],
    qs: [['the value of MAX_NOTE_CHARS in memory.rs', '400'], ['the value of MAX_NOTES in memory.rs', '60'], ['the value of SUMMARY_SECS in rambox.rs', '600'],
      ['the value of COOLDOWN_SECS in rambox.rs', '10'], ['the value of REAP in scheduler.rs', '64'], ['the value of POLL_MS in scheduler.rs', '2']] },
  B: { files: ['crates/shadowzero-cuda/src/mtp.rs', 'crates/shadowzero-host/src/ioring.rs', 'crates/shadowzero-eval/src/score.rs',
      'crates/shadowzero-cuda/src/session_pipeline.rs', 'crates/shadowzero-cuda/src/nvrtc.rs', 'crates/shadowzero-cuda/src/mmq.rs', 'crates/shadowzero-host/src/placement.rs',
      'crates/shadowzero-cuda/src/probe.rs', 'crates/shadowzero-serve/src/p2probe.rs', 'crates/shadowzero-model/src/quant.rs'],
    qs: [['the value of BLOB_BYTES in mtp.rs', '1382400'], ['the value of EXPERT_FF in mtp.rs', '640'], ['the value of FLUSH_AT in ioring.rs', '64'],
      ['the value of IORING_VERSION_3 in ioring.rs', '300'], ['the value of DIM in score.rs', '384'], ['the value of TOP in score.rs', '5']] },
};
const T = TASKS[taskName];
const TASK = `Read these ${T.files.length} files in full with read_file, one file per step, in this order:\n` +
  T.files.map((f, i) => `${i + 1}. ${R}${f}`).join('\n') +
  `\nDo not use any other tool to read them, and do not answer anything until you have read all ${T.files.length}. After the last one, answer these questions with the exact values from the files, as a numbered list, one value per line:\n` +
  T.qs.map((q, i) => `${i + 1}. What is ${q[0]}?`).join('\n');

// ---- the page
const src = fs.readFileSync(R + 'crates/shadowzero-serve/src/ui.rs', 'utf8').replace(/\r\n/g, '\n');
const html = src.slice(src.indexOf('const INDEX_HTML: &str = r##"') + 29, src.indexOf('"##;', src.indexOf('const INDEX_HTML')));
const page = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).sort((a, b) => b.length - a.length)[0];
const stub = new Proxy(function () {}, {
  get: (t, k) => k === Symbol.toPrimitive ? () => '' : k === 'then' ? undefined : k === Symbol.iterator ? function* () {} : k === 'length' ? 0 : stub,
  apply: () => stub, construct: () => stub, set: () => true, has: () => true,
});
const elems = new Map();   // getElementById: an element that keeps what is set on it (the input box's value)
const element = id => { if (!elems.has(id)) { const own = { value: '', checked: false }; elems.set(id, new Proxy(own, { get: (o, k) => k in o ? o[k] : stub[k], set: (o, k, v) => { o[k] = v; return true; } })); } return elems.get(id); };
const doc = new Proxy({}, { get: (o, k) => k === 'getElementById' ? element : stub[k] });
const store = new Map(Object.entries({ shadow_effort: 'low', shadow_tools_enabled: 'true', shadow_self_ctx: arm === 'on' ? 'true' : 'false', shadow_extract_on: 'false',
  // arm 'snap': off, and the 65% state snapshot off too (the page break at 90% stays): separates the snapshot from the model's own collapses
  ...(arm === 'snap' ? { shadow_ctx_snapshot: 'false' } : {}) }));

const reqs = [];   // per chat request: timings and finish reason
async function pageFetch(url, opts) {
  const u = String(url);
  const path = u.startsWith('http') ? new URL(u).pathname : u.split('?')[0];
  const method = (opts && opts.method) || 'GET';
  const json = (v, s) => new Response(JSON.stringify(v), { status: s || 200, headers: { 'content-type': 'application/json' } });
  if (path === '/v1/sessions' && method === 'POST') return json({ id: 'ab-test' });
  if (path.startsWith('/v1/sessions')) return json([]);
  if (path.startsWith('/v1/memory')) return json([]);
  if (path.startsWith('/v1/remote') || path.startsWith('/v1/projects') || path.startsWith('/v1/events')) return json([]);
  const res = await fetch(u.startsWith('http') ? u : BASE + u, opts);
  if (path === '/v1/chat/completions' && res.body) {
    const rec = { t0: Date.now() };
    reqs.push(rec);
    const [a, b] = res.body.tee();
    (async () => {
      let text = '';
      const rd = b.getReader(), dec = new TextDecoder();
      for (;;) { const { done, value } = await rd.read(); if (done) break; text += dec.decode(value, { stream: true }); }
      const tm = [...text.matchAll(/"timings"\s*:\s*(\{[^}]*\})/g)].pop();
      if (tm) try { rec.timings = JSON.parse(tm[1]); } catch (_) {}
      const fr = [...text.matchAll(/"finish_reason"\s*:\s*"(\w+)"/g)].pop();
      rec.finish = fr ? fr[1] : null;
      rec.ms = Date.now() - rec.t0;
    })().catch(() => {});
    return new Response(a, { status: res.status, headers: res.headers });
  }
  return res;
}
const ctx = {
  console: process.env.AB_DEBUG ? console : { log: () => {}, warn: () => {}, error: () => {}, info: () => {}, debug: () => {} }, document: doc, window: stub, navigator: stub, location: stub, history: stub,
  performance: { now: () => Date.now() },
  localStorage: { getItem: k => store.has(k) ? store.get(k) : null, setItem: (k, v) => store.set(k, String(v)), removeItem: k => store.delete(k) },
  fetch: pageFetch, setTimeout, clearTimeout, setInterval: () => 0, clearInterval: () => {}, requestAnimationFrame: () => 0,
  EventSource: function () { return stub; }, WebSocket: function () { return stub; }, ResizeObserver: function () { return stub; },
  MutationObserver: function () { return stub; }, IntersectionObserver: function () { return stub; }, Image: function () { return stub; },
  URL, URLSearchParams, TextEncoder, TextDecoder, TextDecoderStream, AbortController, Response, Headers, ReadableStream,
  Blob: function () { return stub; }, FileReader: function () { return stub; },
  matchMedia: () => stub, getComputedStyle: () => stub, alert: () => {}, confirm: () => true, addEventListener: () => {}, atob, btoa,
};
ctx.globalThis = ctx; ctx.self = ctx;
vm.createContext(ctx);
try { vm.runInContext(page, ctx, { filename: 'page.js' }); } catch (e) { process.stderr.write('page top level stopped: ' + e.message + '\n'); }
const run = code => vm.runInContext(code, ctx);

(async () => {
  const tel = await (await fetch(BASE + '/v1/telemetry')).json();
  const nCtx = tel.process && tel.process.n_ctx;
  await run(`loadTools()`);
  const allow = ['read_file', 'recall', 'notes', 'finish', 'collapse'];
  run(`availableTools = availableTools.filter(t => ${JSON.stringify(allow)}.includes(t.name)); serverCtx = ${nCtx}; modelState = 'ready'; toolsEnabled = true;`);
  const offered = run(`requestTools().map(t => t.name)`);
  ctx.__task = TASK;
  run(`inputEl.value = __task`);
  const t0 = Date.now();
  const p = run(`sendMessage()`);
  const deadline = t0 + 40 * 60 * 1000;
  await Promise.race([p, new Promise(r => setTimeout(r, 40 * 60 * 1000))]);
  while (run(`isGenerating || stepBusy`) && Date.now() < deadline) await new Promise(r => setTimeout(r, 1000));
  await new Promise(r => setTimeout(r, 1500));   // the last stream's timings
  const wall = (Date.now() - t0) / 1000;

  const hist = run(`history.map(m => ({ role: m.role, text: messageText(m) }))`);
  const calls = [];
  for (const m of hist) if (m.role === 'assistant') for (const c of run(`parseToolCallsFromText(${JSON.stringify(m.text)})`)) calls.push(c.name);
  const count = n => calls.filter(c => c === n).length;
  const collapseErr = hist.filter(m => m.role === 'tool' && /^<tool_response>\s*error: /.test(m.text) && /collapse|85%|m\d+/.test(m.text)).length;
  // the answer: the last two assistant messages (a finish call carries it in its arguments)
  const answer = hist.filter(m => m.role === 'assistant').slice(-2).map(m => m.text).join('\n');
  const lines = answer.split('\n');
  const right = T.qs.map((q, i) => {
    const ln = lines.find(l => new RegExp('^\\s*(\\*\\*)?' + (i + 1) + '[.)]').test(l)) || '';
    return new RegExp('(^|[^0-9_])' + q[1] + '([^0-9_]|$)').test(ln.replace(/[_,]/g, '').replace(/^\s*\S+/, ''));
  });
  const anyOrder = T.qs.map(q => new RegExp('(^|[^0-9_])' + q[1] + '([^0-9_]|$)').test(answer.replace(/(\d)[_,](?=\d)/g, '$1')));
  const reads = new Set();
  for (const m of hist) if (m.role === 'assistant') for (const c of run(`parseToolCallsFromText(${JSON.stringify(m.text)})`)) if (c.name === 'read_file') reads.add(String((c.arguments || {}).path || '').replace(/\\/g, '/').split('/').pop());
  // what each collapse call got back (the refusal reasons), and how full the context got
  const collapseOut = [];
  for (let i = 0; i < hist.length; i++) {
    if (hist[i].role !== 'assistant') continue;
    const cs = run(`parseToolCallsFromText(${JSON.stringify(hist[i].text)})`);
    cs.forEach((c, k) => { if (c.name === 'collapse' && hist[i + 1 + k]) collapseOut.push(hist[i + 1 + k].text.replace(/<\/?tool_response>/g, '').trim().slice(0, 160)); });
  }
  const peak = reqs.reduce((x, r) => Math.max(x, r.timings ? ((Number(r.timings.prompt_n) || 0) + (Number(r.timings.cache_n) || 0) + (Number(r.timings.predicted_n) || 0)) / nCtx : 0), 0);
  const sum = k => reqs.reduce((n, r) => n + (Number(r.timings && r.timings[k]) || 0), 0);
  const res = {
    arm, task: taskName, n_ctx: nCtx, tools: offered, wall_s: Math.round(wall), requests: reqs.length,
    right: right.filter(Boolean).length, right_any_order: anyOrder.filter(Boolean).length, of: T.qs.length,
    files_read: T.files.filter(f => reads.has(f.split('/').pop())).length,
    prompt_read: sum('prompt_n'), prompt_cached: sum('cache_n'), generated: sum('predicted_n'),
    cut_off: reqs.filter(r => r.finish === 'length').length,
    collapses_kept: run(`ctxCollapses.length`), collapse_calls: count('collapse'), collapse_refused: collapseErr,
    recalls: count('recall'), reads: count('read_file'), notes: count('notes'), finish: count('finish'),
    pages: run(`ctxSnapshot && ctxSnapshot.pages ? ctxSnapshot.pages.length : 0`), messages: hist.length,
    collapse_results: collapseOut, peak_ctx: Math.round(peak * 100),
    answer_tail: answer.replace(/\s+/g, ' ').slice(-400),
  };
  fs.appendFileSync(out, JSON.stringify(res) + '\n');
  console.log(JSON.stringify(res));
  process.exit(0);
})().catch(e => { console.log(JSON.stringify({ arm, task: taskName, error: String(e && e.stack || e) })); process.exit(1); });
