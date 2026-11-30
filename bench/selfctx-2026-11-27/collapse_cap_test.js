// STATUS 245: the collapse summary cap scales with the span (the real page script of ui.rs in a Node vm, browser objects stubbed).
const fs = require('fs'), vm = require('vm');
const src = fs.readFileSync('J:/ShadowZero/crates/shadowzero-serve/src/ui.rs', 'utf8').replace(/\r\n/g, '\n');
const html = src.slice(src.indexOf('const INDEX_HTML: &str = r##"') + 29, src.indexOf('"##;', src.indexOf('const INDEX_HTML')));
const page = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).sort((a, b) => b.length - a.length)[0];
const stub = new Proxy(function () {}, {
  get: (t, k) => k === Symbol.toPrimitive ? () => '' : k === 'then' ? undefined : k === Symbol.iterator ? function* () {} : k === 'length' ? 0 : stub,
  apply: () => stub, construct: () => stub, set: () => true, has: () => true,
});
const elems = new Map();
const element = id => { if (!elems.has(id)) { const own = { value: '', checked: false }; elems.set(id, new Proxy(own, { get: (o, k) => k in o ? o[k] : stub[k], set: (o, k, v) => { o[k] = v; return true; } })); } return elems.get(id); };
const store = new Map(Object.entries({ shadow_tools_enabled: 'true', shadow_self_ctx: 'true' }));
const ctx = {
  console: { log: () => {}, warn: () => {}, error: () => {}, info: () => {}, debug: () => {} }, document: new Proxy({}, { get: (o, k) => k === 'getElementById' ? element : stub[k] }),
  window: stub, navigator: stub, location: stub, history: stub, performance: { now: () => Date.now() },
  localStorage: { getItem: k => store.has(k) ? store.get(k) : null, setItem: (k, v) => store.set(k, String(v)), removeItem: k => store.delete(k) },
  fetch: async () => new Response('[]'), setTimeout, clearTimeout, setInterval: () => 0, clearInterval: () => {}, requestAnimationFrame: () => 0,
  EventSource: function () { return stub; }, WebSocket: function () { return stub; }, ResizeObserver: function () { return stub; },
  MutationObserver: function () { return stub; }, IntersectionObserver: function () { return stub; }, Image: function () { return stub; },
  URL, URLSearchParams, TextEncoder, TextDecoder, AbortController, Response, Headers, ReadableStream,
  Blob: function () { return stub; }, FileReader: function () { return stub; },
  matchMedia: () => stub, getComputedStyle: () => stub, alert: () => {}, confirm: () => true, addEventListener: () => {}, atob, btoa,
};
ctx.globalThis = ctx; ctx.self = ctx;
vm.createContext(ctx);
try { vm.runInContext(page, ctx); } catch (e) { console.log('page top level stopped: ' + e.message); }
const run = c => vm.runInContext(c, ctx);
let fails = 0;
const check = (name, ok, got) => { console.log((ok ? 'ok   ' : 'FAIL ') + name + (ok ? '' : '  got: ' + JSON.stringify(got))); if (!ok) fails++; };

// a task, then 30 steps of a read call and a CHARS-character result, then the latest step
function setup(chars, frac) {
  run(`serverCtx = 56504; toolsEnabled = true; setSelfCtxOn(true); ctxCollapses = [];
    selfCtxPromptBudget = () => 50000; selfCtxEstTokens = () => ${frac} * 50000;
    history = [{ role: 'user', content: 'task' }];
    for (let i = 0; i < 30; i++) {
      history.push({ role: 'assistant', content: 'step ' + i + '\\n<tool_call>\\n<function=read_file>\\n<parameter=path>\\nf' + i + '.rs\\n</parameter>\\n</function>\\n</tool_call>' });
      history.push({ role: 'tool', content: '<tool_response>\\n' + 'x'.repeat(${chars}) + '\\n</tool_response>' });
    }
    history.push({ role: 'assistant', content: 'last\\n<tool_call>\\n<function=read_file>\\n<parameter=path>\\nz.rs\\n</parameter>\\n</function>\\n</tool_call>' });
    history.push({ role: 'tool', content: '<tool_response>\\nlast\\n</tool_response>' });`);
}
const collapse = (s, e, len) => run(`runCollapseTool({ start: ${s}, end: ${e}, summary: 'y'.repeat(${len}) })`);

check('cap: small span keeps 4000', run('collapseSummaryMax(10000, 0.8)') === 4000, run('collapseSummaryMax(10000, 0.8)'));
check('cap: 36k span gives 6000', run('collapseSummaryMax(36000, 0.8)') === 6000, run('collapseSummaryMax(36000, 0.8)'));
check('cap: 99k span stops at 8000', run('collapseSummaryMax(99000, 0.8)') === 8000, run('collapseSummaryMax(99000, 0.8)'));
check('cap: 99k span at 92% gives 12000', run('collapseSummaryMax(99000, 0.92)') === 12000, run('collapseSummaryMax(99000, 0.92)'));
check('cap: 15k span at 95% gives 5000', run('collapseSummaryMax(15000, 0.95)') === 5000, run('collapseSummaryMax(15000, 0.95)'));
check('cap: 6k span at 95% keeps 4000', run('collapseSummaryMax(6000, 0.95)') === 4000, run('collapseSummaryMax(6000, 0.95)'));

// 20 steps of 3000 chars = ~60k chars: a 5615-char summary (refused before) is taken at 80%
setup(3000, 0.80);
let r = collapse(1, 40, 5615);
check('5615-char summary of a ~60k span at 80% is taken', !r.is_error && /^Collapsed m1-m40/.test(r.output), r.output);
check('the collapse is recorded', run('ctxCollapses.length') === 1, run('ctxCollapses'));

// 9000 chars refused at 80%, taken at 92%
setup(3000, 0.80);
r = collapse(1, 40, 9000);
check('9000 chars at 80% is refused', r.is_error && /at most 8000 for m1-m40/.test(r.output) && /cut about 1000 characters/.test(r.output), r.output);
setup(3000, 0.92);
r = collapse(1, 40, 9000);
check('9000 chars at 92% is taken', !r.is_error, r.output);

// a short span keeps the 4000 cap
setup(1000, 0.80);
r = collapse(1, 6, 4500);
check('4500 chars over a ~3k span is refused at 4000', r.is_error && /at most 4000/.test(r.output), r.output);
r = collapse(1, 6, 1500);
check('1500 chars over the same span is taken', !r.is_error, r.output);

console.log(fails ? `${fails} FAILED` : 'all passed');
process.exit(fails ? 1 : 0);
