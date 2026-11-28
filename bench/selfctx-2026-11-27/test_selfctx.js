const assert = require('assert');
const fs = require('fs');
const vm = require('vm');

const src = fs.readFileSync('J:/ShadowZero/crates/shadowzero-serve/src/ui.rs', 'utf8').replace(/\r\n/g, '\n');
const html = src.slice(src.indexOf('const INDEX_HTML: &str = r##"') + 29, src.indexOf('"##;', src.indexOf('const INDEX_HTML')));
const page = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).sort((a, b) => b.length - a.length)[0];

const stub = new Proxy(function () {}, {
  get: (t, k) => k === Symbol.toPrimitive ? () => '' : k === 'then' ? undefined : k === Symbol.iterator ? function* () {} : k === 'length' ? 0 : stub,
  apply: () => stub, construct: () => stub, set: () => true, has: () => true,
});
const doc = new Proxy({}, { get: () => stub });
const store = new Map(Object.entries({ shadow_effort: 'low', shadow_tools_enabled: 'true', shadow_self_ctx: 'true', shadow_extract_on: 'false' }));
const ctx = {
  console, document: doc, window: stub, navigator: stub, location: stub, history: stub,
  performance: { now: () => Date.now() },
  localStorage: { getItem: k => store.has(k) ? store.get(k) : null, setItem: (k, v) => store.set(k, String(v)), removeItem: k => store.delete(k) },
  fetch: async () => new Response('[]', { status: 200 }),
  setTimeout, clearTimeout, setInterval: () => 0, clearInterval: () => {}, requestAnimationFrame: () => 0,
  EventSource: function () { return stub; }, WebSocket: function () { return stub; }, ResizeObserver: function () { return stub; },
  MutationObserver: function () { return stub; }, IntersectionObserver: function () { return stub; }, Image: function () { return stub; },
  URL, URLSearchParams, TextEncoder, TextDecoder, TextDecoderStream, AbortController, Response, Headers, ReadableStream,
  Blob: function () { return stub; }, FileReader: function () { return stub; },
  matchMedia: () => stub, getComputedStyle: () => stub, alert: () => {}, confirm: () => true, addEventListener: () => {}, atob, btoa,
};
ctx.globalThis = ctx;
ctx.self = ctx;
vm.createContext(ctx);
vm.runInContext(page, ctx, { filename: 'page.js' });

function run(code) { return vm.runInContext(code, ctx); }

// 1. Prompt budget exact parity with engine.rs::fit_context
const expectedBudgets = [
  [17408, 'off',    17408 - 2048 - 8],
  [17408, 'low',    17408 - 3048 - 8],
  [17408, 'medium', 17408 - Math.floor(17408 / 3) - 8],
  [17408, 'high',   17408 - Math.floor(17408 / 3) - 8],
  [17408, 'xhigh',  17408 - Math.floor(17408 / 3) - 8],
  [66560, 'low',    66560 - 3048 - 8],
  [66560, 'xhigh',  66560 - (2048 + 12000) - 8],
];
for (const [sc, eff, want] of expectedBudgets) {
  const got = run(`serverCtx = ${sc}; currentEffort = ${JSON.stringify(eff)}; selfCtxPromptBudget()`);
  assert.strictEqual(got, want, `budget (${sc}, ${eff}) = ${got} != ${want}`);
}

// 2. selfCtxActive + live delta token estimation (excludes thinking, adds newly pushed tool results, recomputes after collapse)
run(`
  serverCtx = 17408; currentEffort = 'low'; toolsEnabled = true; setSelfCtxOn(true);
  availableTools = [{ name: 'read_file' }, { name: 'recall' }, { name: 'collapse' }];
  history.length = 0; ctxCollapses = []; ctxSnapshot = null; resetPromptGauge();
  history.push({ role: 'user', content: 'TASK_M0: read files' });
  history.push({ role: 'assistant', content: 'call 1' });
  history.push({ role: 'tool', content: '<tool_response>\\n' + 'A'.repeat(6600) + '\\n</tool_response>' });
  lastSentHistLen = history.length;
  lastSentCollapseKey = collapseSig();
  lastPromptTokens = 5000;
  lastPromptUsed = 11000; // e.g. includes 6k thinking tokens that should NOT inflate selfCtxEstTokens
`);
assert.strictEqual(run(`selfCtxEstTokens(0)`), 5000, 'no delta yet should equal lastPromptTokens (ignoring thinking)');
const withExtra = run(`
  history.push({ role: 'assistant', content: 'B'.repeat(33) });
  selfCtxEstTokens(3300)
`);
assert.strictEqual(withExtra, 5000 + Math.ceil((33 + 3300) / 3.3), 'delta chars should use /3.3');

// 3. buildContextMessagesH pauses silent shortening up to hardRoom (unlike normal mode)
run(`
  history.length = 0; ctxCollapses = []; ctxSnapshot = null; resetPromptGauge();
  serverCtx = 17408; currentEffort = 'low'; toolsEnabled = true; setSelfCtxOn(true);
  history.push({ role: 'user', content: 'TASK_KEEP_INTACT' });
  for (let i = 0; i < 6; i++) {
    history.push({ role: 'assistant', content: '<tool_call><function=read_file><parameter=path>f' + i + '.rs</parameter></function></tool_call>' });
    history.push({ role: 'tool', content: '<tool_response>\\n(output #' + (i + 1) + ')\\n' + ('L' + i + '_').repeat(2200) + '\\n</tool_response>' });
  }
`);
// Total history is ~39.6k chars: > room*0.8 (32.6k) but <= hardRoom (14352*3.4 = 48.8k)
const selfMsgs = run(`buildContextMessages(history)`);
assert.ok(selfMsgs.every(m => !m.content.includes('[earlier tool output')), 'self-ctx mode must NOT shorten tool outputs below hardRoom');
const normMsgs = run(`setSelfCtxOn(false); const x = buildContextMessages(history); setSelfCtxOn(true); x`);
assert.ok(normMsgs.some(m => m.content.includes('[earlier tool output')), 'normal mode still shortens at room*0.8');

// Exceeding hardRoom still falls back cleanly
run(`
  history.push({ role: 'assistant', content: 'read another' });
  history.push({ role: 'tool', content: '<tool_response>\\n' + 'Z'.repeat(18000) + '\\n</tool_response>' });
`);
const overMsgs = run(`buildContextMessages(history)`);
assert.ok(overMsgs.some(m => m.content.includes('[earlier tool output')), 'hardRoom overflow still compacts as emergency fallback');

// 4. selfCtxTag (<85% no spans vs >=85% spans map)
run(`
  history.length = 0; ctxCollapses = []; ctxSnapshot = null; resetPromptGauge();
  serverCtx = 17408; currentEffort = 'low'; toolsEnabled = true; setSelfCtxOn(true);
  history.push({ role: 'user', content: 'TASK' });
  history.push({ role: 'assistant', content: 'step 1 call' });
  history.push({ role: 'tool', content: '<tool_response>\\n' + 'a'.repeat(3000) + '\\n</tool_response>' });
  history.push({ role: 'assistant', content: 'step 2 parallel calls' });
  history.push({ role: 'tool', content: '<tool_response>\\n' + 'b'.repeat(2500) + '\\n</tool_response>' });
  history.push({ role: 'tool', content: '<tool_response>\\n' + 'c'.repeat(2500) + '\\n</tool_response>' });
  history.push({ role: 'assistant', content: 'step 3 current call' });
  lastSentHistLen = history.length; lastSentCollapseKey = collapseSig();
  lastPromptTokens = 10000; // 10000 / 14352 = 70%
`);
const tagBelow = run(`selfCtxTag(history.length, 300)`);
assert.ok(tagBelow.includes('prompt ') && !tagBelow.includes('(spans:'), `tag below 75% should omit spans: ${tagBelow}`);

run(`lastPromptTokens = 11000;`); // > 75% of 14352 (10764) -> 77%
const tagAbove = run(`selfCtxTag(history.length, 300)`);
assert.ok(tagAbove.includes('(spans: m1-m2') && tagAbove.includes('m3-m5'), `tag >= 75% should list m1-m2 and m3-m5 spans: ${tagAbove}`);

// 5. shouldAutoRollover non-preemption + snapshotHead selfCtx note
assert.strictEqual(
  run(`shouldAutoRollover({ autoRollover: true, cutOff: false, contextError: false, hasToolCalls: true, canRollover: true, historyLen: 10, serverCtx: 17408, ctxLimit: 14352, fullAt: 0.97, prevUsedTokens: 10500, usedTokens: 15000 }).trigger`),
  false,
  'single read_file jumping from 73% past 97% must NOT preempt collapse with page break'
);
assert.strictEqual(
  run(`shouldAutoRollover({ autoRollover: true, cutOff: false, contextError: false, hasToolCalls: true, canRollover: true, historyLen: 10, serverCtx: 17408, ctxLimit: 14352, fullAt: 0.97, prevUsedTokens: 13800, usedTokens: 14000 }).trigger`),
  true,
  'once prevUsedTokens >= 95% and still >= 97% with no collapse, page break fallback fires'
);
const headNote = run(`snapshotHead(history, { upto: 5, text: 'snap', pages: [5] })`);
assert.ok(headNote.includes('do not pass m0-m4 to collapse; only collapse from m5 onward'), headNote);

// 6. runCollapseTool: rejects < 40%, accepts 40-74% with note, auto-snaps tool index -> step bounds,
// auto-expands partial overlap, protects m0 & tail, and recall reads archived verbatim.
run(`lastPromptTokens = 3000;`); // 21% < 40%
const rLow = run(`runCollapseTool({ start: 1, end: 2, summary: 'Read f1 and noted X=42 cleanly.' })`);
assert.strictEqual(rLow.is_error, true, 'collapse below 40% must be rejected');

run(`lastPromptTokens = 10000;`); // ~70% (40-74% soft window)
// Pass tool result m2 as start and mid-batch tool m4 as end -> should auto-snap to m1-m5!
const rSnap = run(`runCollapseTool({ start: 2, end: 4, summary: 'Read f1..f2; saved paths and values VERBATIM_SECRET=9988.' })`);
assert.strictEqual(rSnap.is_error, false, `auto-snap should succeed: ${rSnap.output}`);
assert.ok(rSnap.output.includes('Collapsed m1-m5') && rSnap.output.includes('snapped from m2-m4'), rSnap.output);
assert.ok(rSnap.output.includes('waiting until ~75%'), `early note expected at 70%: ${rSnap.output}`);
assert.strictEqual(run(`ctxCollapses.length`), 1);
assert.deepStrictEqual([run(`ctxCollapses[0].start`), run(`ctxCollapses[0].end`)], [1, 5]);

// Verify recall still reads m2 verbatim
const rec = run(`recallMessages({ message: 2, start: 1, end: 20 })`);
assert.strictEqual(rec.is_error, false);
assert.ok(rec.output.includes('aaaaaaaaaa'), 'recall must still read collapsed original m2');

// Post-collapse estimate reflects shrunken history immediately (no stale pre-collapse tokens)
assert.ok(run(`selfCtxEstTokens(0)`) < 5000, `post-collapse est should reflect shrunken history, got ${run('selfCtxEstTokens(0)')}`);

// Add another completed step m7-m8 and fill context back up to test SELF_CTX_GAP
run(`
  history.push({ role: 'tool', content: '<tool_response>\\nstep3 tool out\\n</tool_response>' });
  history.push({ role: 'assistant', content: 'step 4 call' });
  history.push({ role: 'tool', content: '<tool_response>\\n' + 'd'.repeat(2500) + '\\n</tool_response>' });
  history.push({ role: 'assistant', content: 'step 5 active call' });
  lastSentHistLen = history.length;
  lastSentCollapseKey = collapseSig();
  lastPromptTokens = 12400;
`);
// Wait: ctxCollapses[0].made was 7, now history.length is 11 (11 - 7 = 4 >= 2). To test GAP directly, push gap test with made = history.length - 1:
run(`ctxCollapses[0].made = history.length - 1;`);
const rGap = run(`runCollapseTool({ start: 0, end: 8, summary: 'Should hit gap error first.' })`);
assert.strictEqual(rGap.is_error, true);
assert.ok(rGap.output.includes('messages ago'), rGap.output);

// Advance past gap and test partial overlap absorption + m0 clamping
run(`
  history.push({ role: 'tool', content: '<tool_response>\\nstep5 tool\\n</tool_response>' });
  history.push({ role: 'assistant', content: 'step 6 active' });
  lastSentHistLen = history.length;
  lastSentCollapseKey = collapseSig();
  lastPromptTokens = 12800;
`);
// Partially overlap existing collapse (1..5) with 3..99 and also include m0 -> should snap start->1, end->11 (preserving active m12) and absorb!
const rAbsorb = run(`runCollapseTool({ start: 0, end: 99, summary: 'Merged m1-m11: step1-step5 completed, VERBATIM_SECRET=9988 preserved.' })`);
assert.strictEqual(rAbsorb.is_error, false, `overlap + clamp should succeed: ${rAbsorb.output}`);
assert.strictEqual(run(`ctxCollapses.length`), 1, 'should absorb prior collapse into 1');
assert.deepStrictEqual([run(`ctxCollapses[0].start`), run(`ctxCollapses[0].end`)], [1, 11]);

// Verify buildContextMessages preserves m0 intact and replaces m1-m11 with summary
const sent = run(`buildContextMessages(history)`);
assert.strictEqual(sent[0].content, 'TASK', 'm0 task must stay verbatim');
assert.ok(sent[1].content.includes('[m1-m11, collapsed by you:') && sent[1].content.includes('VERBATIM_SECRET=9988'));
assert.ok(sent[2].content.includes('step 6 active'));

// After rAbsorb invalidated lastSentCollapseKey, post-collapse est drops again
assert.ok(run(`selfCtxEstTokens(0)`) < 5000, `post-collapse est should reflect shrunken history, got ${run('selfCtxEstTokens(0)')}`);

// 7. selfCtxWarned guard + pre-snapshot stale tag neutralization
assert.strictEqual(
  run(`shouldAutoRollover({ autoRollover: true, cutOff: false, contextError: false, hasToolCalls: true, canRollover: true, historyLen: 10, serverCtx: 66560, ctxLimit: 52504, fullAt: 0.97, prevUsedTokens: 50500, selfCtxWarned: false, usedTokens: 51500 }).trigger`),
  false,
  'must not trigger page break when the model has not yet seen a >=75% collapse warning tag'
);
assert.strictEqual(
  run(`shouldAutoRollover({ autoRollover: true, cutOff: false, contextError: false, hasToolCalls: true, canRollover: true, historyLen: 10, serverCtx: 66560, ctxLimit: 52504, fullAt: 0.97, prevUsedTokens: 50500, selfCtxWarned: true, usedTokens: 51500 }).trigger`),
  true,
  'page break fires once the model saw a warning tag and still hit >=97%'
);

run(`
  history.length = 0; ctxCollapses = []; resetPromptGauge();
  serverCtx = 66560; currentEffort = 'xhigh'; toolsEnabled = true; setSelfCtxOn(true);
  for (let i = 0; i < 5; i++) history.push({ role: i === 0 ? 'user' : i % 2 ? 'assistant' : 'tool', content: 'old ' + i });
  history.push({ role: 'assistant', content: 'tail read' });
  history.push({ role: 'tool', content: '<tool_response>\\nfile snippet\\n[m6 · prompt 98% of 52,504-token budget — URGENT: call collapse(start, end, summary) NOW before reading more or older outputs will be truncated (spans: m1-m2 3.0k, m3-m4 4.0k)]\\n</tool_response>' });
  history.push({ role: 'assistant', content: 'post-snap call' });
  history.push({ role: 'tool', content: '<tool_response>\\nok\\n[m8 · prompt 35% of 52,504-token budget]\\n</tool_response>' });
  ctxSnapshot = { upto: 5, tailEnd: 6, text: 'snap', pages: [5] };
`);
const afterSnap = run(`buildContextMessages(history)`);
const m6Sent = afterSnap.find(m => m.role === 'tool' && m.content.includes('file snippet'));
const m8Sent = afterSnap.find(m => m.role === 'tool' && m.content.includes('ok'));
assert.ok(m6Sent && m6Sent.content.includes('[m6 · m0-m4 already condensed into the state snapshot above]') && !m6Sent.content.includes('URGENT: call collapse'), 'tailEnd snapshot must neutralize stale pre-snapshot collapse tag: ' + (m6Sent && m6Sent.content));
assert.ok(m8Sent && m8Sent.content.includes('[m8 · prompt 35% of 52,504-token budget]'), 'post-snapshot tool tag must stay intact');
assert.ok(run(`history[6].content.includes('URGENT: call collapse')`), 'history[6] must not be mutated in place');

run(`ctxSnapshot = { upto: 5, text: 'snap', pages: [5] };`);
const afterLegacySnap = run(`buildContextMessages(history)`);
const m6Legacy = afterLegacySnap.find(m => m.role === 'tool' && m.content.includes('file snippet'));
assert.ok(m6Legacy && m6Legacy.content.includes('[m6 · m0-m4 already condensed into the state snapshot above]'), 'legacy snapshot without tailEnd must still neutralize via spans check');

// 8. unfinishedTurnNudge catches mid-task gerund narration (m4097) while sparing user handoffs & finished answers
const m4097 = "Context is at 85% — collapsing the finished AK 3MF cleanup (its facts are already in my pinned notes), then continuing on the WM joint bug.";
const nGerund = run(`unfinishedTurnNudge(${JSON.stringify(m4097)}, ${JSON.stringify(m4097)}, { toolsEnabled: true, cutOff: false, autoNudges: 0, loopTurns: 5, finishActive: true })`);
assert.ok(nGerund && nGerund.kind === 'dropped_tool_call', 'mid-task collapsing/continuing narration must trigger dropped_tool_call nudge');
const handoff = "Nothing is running and no files were left half-written — suppressor.py builds as-is. Say the word and I'll carry on with the two retainer edits and then verify.py.";
const nHandoff = run(`unfinishedTurnNudge(${JSON.stringify(handoff)}, ${JSON.stringify(handoff)}, { toolsEnabled: true, cutOff: false, autoNudges: 0, loopTurns: 5, finishActive: true })`);
assert.strictEqual(nHandoff, null, 'explicit user handoff must not trigger dropped_tool_call nudge');
const doneAns = "MAX_NOTES is 60 at line 42.";
const nDone = run(`unfinishedTurnNudge(${JSON.stringify(doneAns)}, ${JSON.stringify(doneAns)}, { toolsEnabled: true, cutOff: false, autoNudges: 0, loopTurns: 5, finishActive: true })`);
assert.strictEqual(nDone, null, 'factual final answer must not trigger dropped_tool_call nudge');

console.log('ALL_SELFCTX_TESTS_PASSED (budget parity, live delta est, hardRoom bypass, spans tag, auto-snap, overlap absorb, m0/tail protection, recall, post-snapshot neutralization, gerund nudge)');
