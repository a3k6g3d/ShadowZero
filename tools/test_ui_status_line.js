// STATUS 250: the previous run's closing status line does not stay up (or decide anything) during the next run.
// The real page script of ui.rs in a Node vm, browser objects stubbed, the server answered here:  node tools/test_ui_status_line.js
const fs = require('fs'), vm = require('vm');
const src = fs.readFileSync(require('path').join(__dirname, '..', 'crates', 'shadowzero-serve', 'src', 'ui.rs'), 'utf8').replace(/\r\n/g, '\n');
const html = src.slice(src.indexOf('const INDEX_HTML: &str = r##"') + 29, src.indexOf('"##;', src.indexOf('const INDEX_HTML')));
const page = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).sort((a, b) => b.length - a.length)[0];
const stub = new Proxy(function () {}, {
  get: (t, k) => k === Symbol.toPrimitive ? () => '' : k === 'then' ? undefined : k === Symbol.iterator ? function* () {} : k === 'length' ? 0 : stub,
  apply: () => stub, construct: () => stub, set: () => true, has: () => true,
});
const elems = new Map();
const element = id => { if (!elems.has(id)) { const own = { value: '', checked: false, textContent: '' }; elems.set(id, new Proxy(own, { get: (o, k) => k in o ? o[k] : stub[k], set: (o, k, v) => { o[k] = v; return true; } })); } return elems.get(id); };
const store = new Map(Object.entries({ shadow_tools_enabled: 'false', shadow_extract_on: 'false' }));
const during = [];   // the status line as each chat request goes out
async function pageFetch(url) {
  const path = String(url).split('?')[0];
  const json = v => new Response(JSON.stringify(v), { headers: { 'content-type': 'application/json' } });
  if (path === '/v1/sessions') return json({ id: 'test' });
  if (path === '/v1/chat/completions') {
    during.push(element('timing-info').textContent);
    const chunk = { choices: [{ index: 0, delta: { content: 'Done.' }, finish_reason: null }] };
    const fin = { choices: [{ index: 0, delta: {}, finish_reason: 'stop' }], timings: { prompt_n: 10, cache_n: 0, predicted_n: 2, predicted_ms: 20, prompt_ms: 10 } };
    return new Response(`data: ${JSON.stringify(chunk)}\n\ndata: ${JSON.stringify(fin)}\n\ndata: [DONE]\n\n`, { headers: { 'content-type': 'text/event-stream' } });
  }
  return json([]);
}
const ctx = {
  console: { log: () => {}, warn: () => {}, error: () => {}, info: () => {}, debug: () => {} }, document: new Proxy({}, { get: (o, k) => k === 'getElementById' ? element : stub[k] }),
  window: stub, navigator: stub, location: stub, history: stub, performance: { now: () => Date.now() },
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
try { vm.runInContext(page, ctx); } catch (e) { console.log('page top level stopped: ' + e.message); }
const run = c => vm.runInContext(c, ctx);
let fails = 0;
const check = (name, ok, got) => { console.log((ok ? 'ok   ' : 'FAIL ') + name + (ok ? '' : '  got: ' + JSON.stringify(got))); if (!ok) fails++; };

(async () => {
  run(`serverCtx = 56504; modelState = 'ready'; toolsEnabled = false;`);
  for (const left of ['Completed in 6603.15s', 'Generation stopped by user', 'Interrupted to send your message', 'Failed - nothing was generated', 'Stopped after 3.00s: x']) {
    during.length = 0;
    element('timing-info').textContent = left;
    run(`history.length = 0; inputEl.value = 'hi'`);
    await run(`sendMessage()`);
    const after = element('timing-info').textContent;
    check(`"${left}" is gone while the next run goes`, during.length > 0 && during[0] !== left, during);
    check(`  and that run ends as completed`, /^Completed in \d/.test(after), after);
  }
  // a line that is not a closing line is kept
  during.length = 0;
  element('timing-info').textContent = 'Rolled over to a new chat with pinned notes';
  run(`history.length = 0; inputEl.value = 'hi'`);
  await run(`sendMessage()`);
  check('another notice is left up', during[0] === 'Rolled over to a new chat with pinned notes', during);
  console.log(fails ? `${fails} FAILED` : 'all passed');
  process.exit(fails ? 1 : 0);
})().catch(e => { console.log(String(e && e.stack || e)); process.exit(1); });
