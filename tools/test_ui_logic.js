// The chat page's own logic (pinned notes, recall of old messages, the numbered summary of folded turns) run in Node on a fake conversation: node tools/test_ui_logic.js
const fs = require('fs');
const path = require('path');
const ui = fs.readFileSync(path.join(__dirname, '..', 'crates', 'shadowzero-serve', 'src', 'ui.rs'), 'utf8');
function grab(name) {
  let i = ui.indexOf('function ' + name + '(');
  if (i < 0) throw new Error('no ' + name);
  if (i >= 6 && ui.slice(i - 6, i) === 'async ') i -= 6;
  let j = ui.indexOf('{', i), d = 0, k = j;
  for (; k < ui.length; k++) { if (ui[k] === '{') d++; else if (ui[k] === '}') { d--; if (d === 0) break; } }
  return ui.slice(i, k + 1);
}
const names = ['finishHasDecline', 'finishCardHtml', 'finishJsonArray', 'finishLooseLine', 'pairAddressesHtml', 'hasVault', 'notesOverflow', 'finishItemText', 'finishItems', 'parseFinish', 'readOnlyStreak', 'treadmillNote', 'cleanToolTags', 'strayToolReply', 'notesChange', 'notesSplit', 'spillNotes', 'runNotesTool', 'withNotes', 'recallMessages', 'buildContextMessagesH', 'buildContextMessages', 'findToolCallSpans', 'parseToolCallsFromText', 'unclosedNextParam', 'hasMalformedToolCall', 'stripToolCalls', 'messageText', 'unwrapToolResponse', 'latestDecodeSpeed', 'formatCtxUsage', 'classifyEmptyStop', 'unfinishedTurnNudge', 'parseSessionsList', 'shouldAutoRollover', 'buildRolloverPrompt', 'renderMediaCardsHtml', 'toolKind', 'toolStep', 'toolDetailHtml', 'toolCardHtml', 'toolGroupText', 'toolGroupHtml', 'executeLocalTool', 'executeLocalToolRemote', 'sortChatsNewestFirst', 'partitionProjectChats', 'archiveOlderKeepCount', 'resolveInitialRestore', 'filterRequestTools', 'chatTitle', 'saveCurrent'];
function grabConst(name) {
  const i = ui.indexOf('const ' + name + ' =');
  if (i < 0) throw new Error('no ' + name);
  return ui.slice(i, ui.indexOf(';', i) + 1);
}
const src = ['READ_ONLY_TOOLS', 'PROGRESS_TOOLS', 'MODEL_URL'].map(grabConst).join('\n') + '\n' + names.map(grab).join('\n');
// the page's own defaults for the two shortening levers (STATUS 126), so the tests follow them
const lev = /let ctxPreviewChars = (\d+), ctxWorkShare = ([\d.]+);/.exec(ui);
if (!lev) throw new Error('no ctx levers');
const LEVERS = { ctxPreviewChars: +lev[1], ctxWorkShare: +lev[2] };
const factory = new Function('state', `
  const NOTES_MAX = 6000;
  let availableTools = state.availableTools || [];
  let currentProjectId = state.currentProjectId || null;
  let scratchpad = state.scratchpad;
  let notesPrev = '';
  const history = state.history;
  let serverCtx = state.serverCtx;
  let collapseTools = !!state.collapseTools;
  const baseName = p => String(p === undefined || p === null ? '' : p).replace(/[\\/]+$/, '').split(/[\\/]/).pop() || String(p);
  const clipText = (s, n) => { s = String(s === undefined || s === null ? '' : s).replace(/\s+/g, ' ').trim(); return s.length > n ? s.slice(0, n - 1) + '\u2026' : s; };
  let ctxPreviewChars = state.ctxPreviewChars, ctxWorkShare = state.ctxWorkShare;
  const renderNotes = () => {};
  let currentChatId = state.currentChatId === undefined ? null : state.currentChatId;
  let chats = state.chats || [];
  let chatEpoch = state.chatEpoch || 0;
  let projects = state.projects || [];
  let isGenerating = !!state.isGenerating, stepBusy = !!state.stepBusy;
  const messagesEl = state.messagesEl || { innerHTML: '', scrollTop: 0, scrollHeight: 0 };
  const renderSaved = state.renderSaved || (() => {});
  const renderActiveProjectPill = () => {}, renderChatList = () => {}, renderProjectsList = () => {}, rememberLastContext = () => {};
  const escapeHtml = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  const timingInfo = { textContent: '' }, document = { getElementById: () => ({}) };
  const fetch = state.fetch || (async () => ({ ok: true, json: async () => ({}) }));
  // the page's context machinery the grabbed fold code calls (added 2026-12-03 when snapshots and self-ctx grew): stubs, off by default
  const toolsEnabled = true, requestTools = state.requestTools || [];
  const currentEffort = 'medium', thinkBudget = 0, systemPrompt = '';
  const SELF_CTX_KEEP_TAIL = 6, SELF_CTX_AT = 0.75;
  let lastPromptTokens = 0, lastSentHistLen = 0, lastSentCollapseKey = '';
  const collapseSig = () => '', ctxCollapses = [];
  const validCollapses = () => [];
  const selfCtxActive = () => !!state.selfCtxOn;
  const selfCtxPromptBudget = () => Math.max(1024, serverCtx - 1024);
  const selfCtxEstTokens = () => 0, selfCtxOn = !!state.selfCtxOn;
  const snapshotsUsed = () => !!(state.ctxSnapshotOn || state.pageBreakOn);
  let ctxSnapshot = null; const pageBreakOn = !!state.pageBreakOn;
  const validSnapshot = () => null, snapshotHead = () => '';
  const neutralizePreSnapshotSelfCtxTag = () => {};
  const stripPlaceholderCalls = t => ({ text: String(t) });
  let replaceOnSave = false;   // set by Resend on the page (ui.rs 6543)
  let hiddenMsgs = new Set();  // hidden chat bubbles (ui.rs 2186), saveCurrent reads it
  const liveClient = 'page-test';   // x-shadow-client header id (ui.rs 6364)
  const foldTurns = () => {}, pinFromHistory = () => {};   // page-side adopt hooks (ui.rs 4588, 3412)
  ${src}
  return { cleanToolTags, strayToolReply, finishHasDecline, finishCardHtml, finishJsonArray, finishLooseLine, pairAddressesHtml, hasVault, notesOverflow, notesSplit, spillNotes, toolStep, toolKind, toolGroupText, setTools: v => { availableTools = v; }, finishItemText, finishItems, parseFinish, readOnlyStreak, treadmillNote, runNotesTool, withNotes, recallMessages, buildContextMessages, parseToolCallsFromText, stripToolCalls, latestDecodeSpeed, formatCtxUsage, classifyEmptyStop, unfinishedTurnNudge, parseSessionsList, shouldAutoRollover, buildRolloverPrompt, renderMediaCardsHtml, toolGroupHtml, executeLocalTool, executeLocalToolRemote, sortChatsNewestFirst, partitionProjectChats, archiveOlderKeepCount, resolveInitialRestore, filterRequestTools, saveCurrent, getHistory: () => history, getNotes: () => scratchpad, setNotes: v => { scratchpad = v; }, getChats: () => chats, getChatId: () => currentChatId, setChatId: v => { currentChatId = v; }, setEpoch: v => { chatEpoch = v; }, setBusy: (g, b) => { isGenerating = g; stepBusy = b; } };
`);
let fails = 0;
const ok = (c, m) => { if (!c) { fails++; console.log('FAIL:', m); } else console.log('ok:  ', m); };

// ---- notes tool and injection
const st = { scratchpad: '', history: [], serverCtx: 25600, ...LEVERS };
const t = factory(st);
ok(t.runNotesTool({}).output === 'Your notes are empty.', 'empty notes are reported');
ok(t.runNotesTool({ text: 'PLAN: edit ui.rs line 2415' }).output.startsWith('Notes saved'), 'text replaces the notes');
t.runNotesTool({ append: 'FACT: the table is built in dashRender' });
ok(t.getNotes() === 'PLAN: edit ui.rs line 2415\nFACT: the table is built in dashRender', 'append adds a line');
const big = t.runNotesTool({ text: 'x'.repeat(6001) });
ok(big.is_error && t.getNotes().startsWith('PLAN'), 'notes over the limit are refused and the old ones kept');
const toolMsg = { role: 'tool', content: '<tool_response>\nfile text\n</tool_response>' };
const w1 = t.withNotes([{ role: 'user', content: 'hi' }, toolMsg]);
ok(w1[1].content.endsWith('[Your notes so far - pinned, never shortened; change them with the notes tool]\nPLAN: edit ui.rs line 2415\nFACT: the table is built in dashRender\n</tool_response>') && w1[1].content.startsWith('<tool_response>\nfile text'), 'notes go inside the last tool response');
ok(w1[0].content === 'hi' && toolMsg.content === '<tool_response>\nfile text\n</tool_response>', 'earlier messages and the history message are not touched');
const w2 = t.withNotes([{ role: 'user', content: 'question' }]);
ok(w2[0].content.startsWith('question\n\n[Your notes so far'), 'notes are appended to a user message');
const w3 = t.withNotes([{ role: 'user', content: [{ type: 'image_url', image_url: { url: 'x' } }, { type: 'text', text: 'look' }] }]);
ok(w3[0].content[1].text.startsWith('look\n\n[Your notes so far') && w3[0].content[0].type === 'image_url', 'notes go in the last text part of a message with a picture');
// ---- the pinned notes when they overflow, and the notes vault (STATUS 188): what is free is said, and with the vault where the rest goes
t.setNotes('x'.repeat(4751));
const ov1 = t.runNotesTool({ append: 'y'.repeat(1300) });
ok(ov1.is_error && t.getNotes().length === 4751, 'vault: an append over the limit is refused and the notes kept');
ok(ov1.output.includes('at most 1248 more') && ov1.output.includes('Shorten them'), 'vault: without the vault the overflow says how much an append can add and to shorten');
t.setTools([{ name: 'note_write' }, { name: 'note_read' }]);
const ov2 = t.runNotesTool({ text: 'z'.repeat(7000), force: true });
ok(!ov2.is_error && ov2.spill && ov2.spill.wouldBe === 7000, 'vault: with the vault an over-long save is a spill to the vault (STATUS 267), not a refusal');
const ov2m = t.notesOverflow(7000, 4751, false, true);
ok(ov2m.includes('1249 are free') && ov2m.includes('note_write') && ov2m.includes('[[link]]'), 'vault: the refusal used when the vault write fails points to note_write and a [[link]]');
ok(t.hasVault() === true, 'vault: hasVault sees note_write offered');
t.setTools([]);
ok(t.hasVault() === false, 'vault: no note_write, no vault');
ok(JSON.stringify(t.toolStep({ name: 'note_write', arguments: { path: 'RSI/plan', text: 'x' } })) === JSON.stringify(['Wrote note', 'RSI/plan', false]), 'vault: a write is shown as Wrote note');
ok(t.toolStep({ name: 'note_write', arguments: { path: 'plan', mode: 'append', text: 'x' } })[0] === 'Added to note', 'vault: an append is shown as Added to note');
ok(t.toolStep({ name: 'note_write', arguments: { path: 'plan', mode: 'delete' } })[0] === 'Deleted note', 'vault: a delete is shown as Deleted note');
ok(t.toolStep({ name: 'note_write', arguments: { path: 'plan', find: 'a', text: 'b' } })[0] === 'Changed note', 'vault: a find-and-replace is shown as Changed note');
ok(t.toolStep({ name: 'note_read', arguments: {} })[0] === 'Listed the notes' && t.toolStep({ name: 'note_read', arguments: { path: 'plan' } })[0] === 'Read note', 'vault: note_read is a list without a path, a read with one');
ok(t.toolStep({ name: 'note_search', arguments: { query: 'kernels' } })[0] === 'Searched the notes for', 'vault: note_search is shown as a search of the notes');
ok(t.readOnlyStreak('note_read', 3) === 4 && t.readOnlyStreak('note_search', 4) === 5 && t.readOnlyStreak('note_write', 5) === 0, 'vault: reading notes counts as reading, writing one is progress');
for (const n of ['cmd', 'read_file', 'edit_file', 'write_file', 'grep', 'search', 'web_search', 'web_fetch', 'recall', 'notes', 'note_write', 'note_read', 'note_search', 'mcp__x__y']) {
  let label = '';
  try { label = t.toolGroupText([t.toolKind(n)], 0, false); } catch (e) { label = 'THREW ' + e.message; }
  ok(label && !label.startsWith('THREW'), 'vault: the group label of ' + n + ' is ' + label);
}
ok(t.toolGroupText(['vault', 'vault', 'read'], 1, false) === 'Used the notes vault 2 times, read 1 file · 1 failed', 'vault: two vault calls and a read in one group');
ok(t.toolGroupText(['no-such-kind'], 0, false) === 'Used 1 tool', 'vault: a kind without a phrase does not throw');
// ---- the closing report when a list is JSON text with a trailing comma (a screenshot of 2026-11-21: '["Identified ...",' and a lone ']' drawn as two items, and as two answer buttons)
{
  const eq = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  const done = '[\n  "Identified the root cause of the slowdown in code",\n]';
  ok(eq(t.finishItems(done), ['Identified the root cause of the slowdown in code']), 'finish: a JSON list with a trailing comma is one item, no lone bracket');
  const f = t.parseFinish({ done, pending: '["Nothing implemented or measured yet",\n]', question: 'Which path should I implement first?', options: '["A + B: the no-rebuild levers now (recommended)",\n]' });
  ok(eq(f.options, ['A + B: the no-rebuild levers now (recommended)']) && eq(f.pending, ['Nothing implemented or measured yet']), 'finish: the answer buttons and the pending list from such text have no bracket button');
  ok(eq(t.finishItems('["a", "b",]'), ['a', 'b']) && eq(t.finishItems('[{"item": "x"},\n]'), ['x']), 'finish: trailing commas in one line and after an object');
  // not JSON at all inside the brackets (an unescaped quote): one item a line, the marks off
  ok(eq(t.finishItems('[\n"A: the "no-rebuild" levers",\n"C: the 128k fix"\n]'), ['A: the "no-rebuild" levers', 'C: the 128k fix']), 'finish: a list that only looks like JSON loses its brackets, quotes and commas');
  ok(eq(t.finishItems("['one',\n'two']"), ['one', 'two']), 'finish: single quotes');
  // plain text is left as it was: a line may end with a comma, a bracket in the middle is text
  ok(eq(t.finishItems('first thing,\nsecond [draft] thing'), ['first thing,', 'second [draft] thing']), 'finish: plain lines keep their commas and brackets');
  ok(eq(t.finishItems('["valid", "json"]'), ['valid', 'json']), 'finish: valid JSON is read as before');
  ok(t.finishJsonArray('[1, 2,]').length === 2 && t.finishJsonArray('[not json') === null, 'finish: the lenient JSON reader');
  ok(t.finishLooseLine(']') === '' && t.finishLooseLine('["x",') === 'x', 'finish: a bare bracket line is empty');
}
// ---- the closing card always lets the user decline (a screenshot of 2026-11-21: one option, the recommendation, and no way to say no)
{
  const card = (options, question = 'Which path should I implement first?') => t.finishCardHtml({ done: ['x'], pending: [], question, options });
  const one = card(['A + B: the no-rebuild levers (recommended)']);
  ok(one.includes('>A + B: the no-rebuild levers (recommended)</button>') && one.includes('>Not now</button>'), 'finish card: one offered answer gets a Not now button beside it');
  ok((card(['Yes, do it', 'Not now']).match(/Not now/g) || []).length === 1, 'finish card: an offered Not now is not doubled');
  for (const d of ['No, leave it', 'Skip this', 'Keep it as is', 'Do nothing', 'not yet', 'Later']) ok(!card(['Yes', d]).includes('fin-decline'), 'finish card: "' + d + '" already declines');
  ok(card(['Yes, commit it', 'Nobody else']).includes('fin-decline'), 'finish card: a word that only starts like no ("Nobody") is not a decline');
  ok(!t.finishCardHtml({ done: ['x'], pending: [], question: 'What name should it have?', options: [] }).includes('Not now'), 'finish card: a question without answers to click gets no button (the user types)');
  ok(!t.finishCardHtml({ done: ['x'], pending: ['y'], question: '', options: [] }).includes('fin-opts'), 'finish card: no question, no buttons');
}
// ---- Settings -> Remote access: the addresses to type into the app (STATUS 191)
{
  const info = { port: 8081, reachable_from_network: true, tailscale: true, addresses: [{ kind: 'tailnet', host: '100.95.23.34', url: 'http://100.95.23.34:8081' }, { kind: 'lan', host: '10.0.0.2', url: 'http://10.0.0.2:8081' }] };
  const h = t.pairAddressesHtml(info);
  ok(h.indexOf('Tailscale') >= 0 && h.indexOf('Tailscale') < h.indexOf('Wi-Fi / LAN') && h.includes('http://100.95.23.34:8081') && h.includes('http://10.0.0.2:8081'), 'remote access: the Tailscale address is listed before the LAN one');
  ok((h.match(/Copy<\/button>/g) || []).length === 2 && !h.includes('cannot reach it') && !h.includes('was not found'), 'remote access: a Copy button each and no warning when all is well');
  const lo = t.pairAddressesHtml({ ...info, reachable_from_network: false });
  ok(lo.includes('cannot reach it') && lo.includes('--host 0.0.0.0'), 'remote access: a server on 127.0.0.1 only is said to be unreachable, with the flag');
  const nots = t.pairAddressesHtml({ ...info, tailscale: false, addresses: [info.addresses[1]] });
  ok(nots.includes('Tailscale was not found') && nots.includes('http://10.0.0.2:8081'), 'remote access: no Tailscale on the PC is said, the LAN address still listed');
  ok(t.pairAddressesHtml({ reachable_from_network: true, tailscale: false, addresses: [] }).includes('No network address was found'), 'remote access: no address at all is said');
  const evil = t.pairAddressesHtml({ ...info, addresses: [{ kind: 'lan', host: 'x', url: 'http://"><img src=x onerror=alert(1)>' }] });
  ok(!evil.includes('<img') && evil.includes('&lt;img'), 'remote access: an address is escaped');
}
t.setNotes('');
{
  let sent = null;
  const tp = factory({ ...st, currentProjectId: 'p19abc', fetch: async (url, o) => { sent = JSON.parse(o.body); return { ok: true, json: async () => ({ name: 'note_read', output: 'x', is_error: false }) }; } });
  tp.executeLocalToolRemote('note_read', { path: 'plan' }).then(() => ok(sent && sent.project_id === 'p19abc' && sent.arguments.path === 'plan', 'vault: a tool call carries the chat\'s project id'));
}
// ---- the closing report (`finish`): items that are objects were drawn as "[object Object]" (a screenshot of 2026-11-19)
ok(JSON.stringify(t.finishItems('- a\n2) b\n')) === JSON.stringify(['a', 'b']), 'finish: lines lose their bullets and numbers');
ok(JSON.stringify(t.finishItems(['x', 'y'])) === JSON.stringify(['x', 'y']), 'finish: an array of strings is kept');
ok(JSON.stringify(t.finishItems([{ item: 'built the APK', status: 'ok' }, { text: 'edited Screens.kt' }])) === JSON.stringify(['built the APK (ok)', 'edited Screens.kt']), 'finish: objects with a text field are read, the other plain fields in brackets');
ok(JSON.stringify(t.finishItems('[{"what":"ran the tests","result":"not run"}]')) === JSON.stringify(['ran the tests (not run)']), 'finish: a JSON array of objects given as a string');
ok(JSON.stringify(t.finishItems([{ foo: 'one', bar: 'two' }])) === JSON.stringify(['one - two']), 'finish: an object with no known field joins its values');
ok(!t.finishItems([{ a: { b: 'deep' } }, {}, null, 7]).some(x => x.includes('[object')), 'finish: nothing is ever drawn as [object Object]');
ok(t.parseFinish({ done: [{ item: 'x' }], pending: [{ item: 'y' }, { item: 'z' }] }).pending.length === 2, 'finish: parseFinish takes the object items too');

t.setNotes('');
ok(t.withNotes([{ role: 'user', content: 'hi' }])[0].content === 'hi', 'no notes, no change');

// ---- recall of messages
st.history.push({ role: 'user', content: 'Add a latency panel.\nIt needs p50 and p95.\nAnd a queue-wait column.' });
st.history.push({ role: 'assistant', content: 'Plan: 1) read ui.rs 2) add the card' });
st.history.push({ role: 'tool', content: '<tool_response>\n(output #7)\nline a\nline b NEEDLE here\nline c\n</tool_response>' });
const r1 = t.recallMessages({ message: 0, start: 2, end: 3 });
ok(r1.output.includes('message m0 (user), lines 2-3 of 3') && r1.output.includes('p50 and p95') && r1.output.includes('queue-wait') && !r1.output.includes('latency panel'), 'recall message by number and lines');
const r2 = t.recallMessages({ message: 'm2', query: 'needle' });
ok(r2.output.includes('line b NEEDLE here') && !r2.output.includes('line a') && !r2.output.includes('(output #7)'), 'recall message m2 by text, header dropped');
ok(t.recallMessages({ message: 9 }).is_error, 'an unknown message is an error');
const r3 = t.recallMessages({ query: 'queue-wait' });
ok(r3.output.startsWith('m0:3| And a queue-wait column.'), 'a text alone searches all messages');

// ---- the fold names its messages
const h = [];
for (let k = 1; k <= 14; k++) {
  h.push({ role: 'user', content: `Turn ${k}: ` + 'question words '.repeat(60) });
  h.push({ role: 'assistant', content: `Answer ${k}: ` + 'answer words '.repeat(60) + '\n<tool_call>\n<function=cmd>\n<parameter=command>\ndir\n</parameter>\n</function>\n</tool_call>' });
  h.push({ role: 'tool', content: '<tool_response>\n(output #' + k + ')\n' + 'listing '.repeat(120) + '\n</tool_response>' });
}
h.push({ role: 'user', content: 'What did we find?' });
const f = factory({ scratchpad: '', history: h, serverCtx: 8000, ...LEVERS });
const out = f.buildContextMessages(h);
const first = out[0].content;
ok(/\[Earlier conversation summary/.test(first) && /recall message=N/.test(first), 'the summary says how to read a turn in full');
ok(/Turn 1 \(messages m0-m2\): User: "Turn 1:/.test(first), 'the first folded turn is m0-m2');
ok(/Turn 2 \(messages m3-m5\): User: "Turn 2:/.test(first), 'the second folded turn continues at m3');
const shortened = out.filter(m => m.role === 'tool' && /earlier tool output/.test(m.content));
ok(shortened.every(m => /recall (with id \d+|with message \d+)/.test(m.content)), 'a shortened output says how to read it again: ' + (shortened[0] ? shortened[0].content.slice(0, 140).replace(/\n/g, ' ') : 'none shortened'));
ok(out[out.length - 1].content === 'What did we find?', 'the last message is kept');

// ---- one long agent run (a single user message, 85 steps, big outputs): the oldest steps fold into one line each
const run = [{ role: 'user', content: 'Improve the dashboard: add p50/p95, acceptance rate, expert tiers.' }];
for (let k = 1; k <= 85; k++) {
  run.push({ role: 'assistant', content: `Step ${k}: reading the part I need.\n<tool_call>\n<function=read_file>\n<parameter=path>\ncrates/shadowzero-serve/src/ui.rs\n</parameter>\n<parameter=start>\n${k * 10}\n</parameter>\n<parameter=end>\n${k * 10 + 40}\n</parameter>\n</function>\n</tool_call>` });
  run.push({ role: 'tool', content: `<tool_response>\n(output #${k})\n` + `line of code number ${k} `.repeat(300) + '\n</tool_response>' });
}
const g = factory({ scratchpad: '', history: run, serverCtx: 25600, ...LEVERS });
const sz = m => (typeof m.content === 'string' ? m.content.length : 0);
const room = Math.max(6000, (25600 - 3800) * 3);
const folded = g.buildContextMessages(run);
const totalFolded = folded.reduce((n, m) => n + sz(m), 0);
ok(totalFolded < room * 0.8, `the run fits: ${totalFolded} of ${room} characters (it was ${run.reduce((n, m) => n + sz(m), 0)})`);
ok(/\[Earlier steps of this task, shortened/.test(folded[0].content) && /\[The task\]\nImprove the dashboard/.test(folded[0].content), 'the first message carries the steps summary and still the task');
ok(/- m\d+-m\d+: read_file\(crates.shadowzero-serve.src.ui\.rs \d+-\d+\) -> output #\d+ \| Step \d+: reading the part I need\./.test(folded[0].content), 'a step line names its messages, the call, the output number and the note');
ok(folded[1].role === 'assistant', 'the first message after the task is an assistant message (a step starts there)');
const tailSame = JSON.stringify(folded.slice(-8)) === JSON.stringify(run.slice(-8).map((m, i) => (m.role === 'tool' && i < 8 ? folded[folded.length - 8 + i] : m)));
ok(folded.slice(-2).every((m, i) => m.content === run[run.length - 2 + i].content), 'the last step is kept whole');
ok(folded.length < run.length * 0.7, `messages: ${folded.length} of ${run.length}`);
// message numbers continue where the fold stopped
const m1 = /- m(\d+)-m(\d+): read_file/.exec(folded[0].content.split('\n').slice(-12).join('\n'));
ok(m1 && Number(m1[2]) < run.length - 8, 'the newest folded line ends before the kept tail');
// a very long run (260 steps): the oldest lines merge into one, the newest 40 stay
const NL = String.fromCharCode(10);
const longRun = [{ role: 'user', content: 'Task.' }];
for (let k = 1; k <= 260; k++) {
  longRun.push({ role: 'assistant', content: ['Step ' + k + '.', '<tool_call>', '<function=grep>', '<parameter=pattern>', 'foo' + k, '</parameter>', '</function>', '</tool_call>'].join(NL) });
  longRun.push({ role: 'tool', content: ['<tool_response>', '(output #' + k + ')', 'match line '.repeat(200), '</tool_response>'].join(NL) });
}
const foldedLong = factory({ scratchpad: '', history: longRun, serverCtx: 25600, ...LEVERS }).buildContextMessages(longRun);
const lines = foldedLong[0].content.split(NL).filter(l => l.startsWith('- m'));
ok(lines.length <= 41 && /^- m1-m\d+: \d+ earlier steps \(grepx\d+\)/.test(lines[0]), 'the oldest steps are merged into one line: ' + lines[0]);
ok(foldedLong.reduce((n, m) => n + sz(m), 0) < room * 0.8, 'the 260-step run fits too');
// a short run is left alone
const small = run.slice(0, 7);
ok(JSON.stringify(g.buildContextMessages(small)) === JSON.stringify(small), 'a short run is not touched');

// ---- the working set: the newest tool outputs stay whole within a budget, older ones shrink
const NL2 = String.fromCharCode(10);
const ws = [{ role: 'user', content: 'Edit the code.' }];
for (let k = 1; k <= 10; k++) {
  ws.push({ role: 'assistant', content: ['Step ' + k + '.', '<tool_call>', '<function=read_file>', '<parameter=path>', 'a.rs', '</parameter>', '</function>', '</tool_call>'].join(NL2) });
  ws.push({ role: 'tool', content: ['<tool_response>', '(output #' + k + ')', 'x'.repeat(4200), '</tool_response>'].join(NL2) });
}
const wsOut = factory({ scratchpad: '', history: ws, serverCtx: 14000, ...LEVERS }).buildContextMessages(ws);
const wsTools = wsOut.filter(m => m.role === 'tool');
const wsWhole = wsTools.map(m => m.content.length > 4000);
ok(wsWhole.length === 10 && wsWhole[9] && wsWhole[8], 'the newest two tool outputs stay whole (a working set of more than one)');
ok(!wsWhole[8 - 1] || wsTools.slice(0, 7).some(m => m.content.startsWith('<tool_response>' + NL2 + '[earlier tool output')), 'older outputs shrink to previews');
ok(wsTools[0].content.includes('[earlier tool output #1 '), 'the oldest output is a preview that names its number');
const wsBudget = Math.max(6000, (14000 - 3800) * 3) * 0.3;
ok(wsTools.filter(m => m.content.length > 4000).length * 4300 <= wsBudget + 4300 * 1 + 1, 'the whole outputs fit the budget (the last step always stays)');

// ---- the read-only treadmill: a note after 8 and again from 14, reset by notes or an edit
const tm = factory({ scratchpad: '', history: [], serverCtx: 25600, ...LEVERS });
let streak = 0;
const notes = [];
for (let i = 1; i <= 20; i++) {
  streak = tm.readOnlyStreak(i % 2 ? 'read_file' : 'recall', streak);
  const n = tm.treadmillNote(streak);
  if (n) notes.push([streak, n.slice(0, 40)]);
}
ok(streak === 20 && JSON.stringify(notes.map(x => x[0])) === JSON.stringify([8, 14, 18]), 'notes at 8, then 14 and every 4 after: ' + JSON.stringify(notes.map(x => x[0])));
ok(/read-only calls in a row without saving notes or editing/.test(notes[0][1] + tm.treadmillNote(8)) && /Stop reading/.test(tm.treadmillNote(14)), 'the first note asks for notes and an edit, the second says stop reading');
ok(tm.readOnlyStreak('notes', 12) === 0 && tm.readOnlyStreak('replace_lines', 12) === 0 && tm.readOnlyStreak('edit_file', 12) === 0, 'notes and edits reset the streak');
ok(tm.readOnlyStreak('cmd', 5) === 5 && tm.readOnlyStreak('web_fetch', 5) === 5, 'other tools neither add nor reset');
ok(tm.treadmillNote(7) === '' && tm.treadmillNote(9) === '' && tm.treadmillNote(15) === '', 'no note in between');

// ---- header decode speed matches last reply and empty/malformed stops explain why
ok(Math.abs(tm.latestDecodeSpeed({ process: { tok_per_sec: 52.6 }, recent: [{ completion_tokens: 100, predicted_ms: 2000 }, { completion_tokens: 595, predicted_ms: 10000 }] }) - 59.5) < 1e-6, 'header speed uses last reply decode speed');
ok(Math.abs(tm.latestDecodeSpeed({ process: { tok_per_sec: 52.6 }, recent: [] }) - 52.6) < 1e-6, 'header speed falls back to session avg when recent is empty');
ok(tm.classifyEmptyStop('', 'thought', false).reason === 'model ended turn with an empty reply' && /after thinking/.test(tm.classifyEmptyStop('', 'thought', false).title), 'empty reply after thinking explains why it stopped');
ok(tm.classifyEmptyStop('<tool_call><function=edit_file>', '', false).reason === 'incomplete or unrecognized tool call', 'unparsed tool_call stripped to empty explains why it stopped');
ok(tm.classifyEmptyStop('', '', true).reason === 'cut off at the context limit', 'cut-off empty reply classifies as context limit');
ok(tm.unfinishedTurnNudge('The server side of F2 is complete and compiles. Now the client rewiring in ui.rs. Let me read the exact chat-store block:', '...', { toolsEnabled: true, finishActive: true, loopTurns: 5, cutOff: false, autoNudges: 0 })?.kind === 'dropped_tool_call', 'trailing colon mid-task triggers dropped_tool_call nudge');
ok(tm.unfinishedTurnNudge("No dashmap — std `Mutex<HashMap>` + oneshot is fine. Now the server-side gate module, mirroring the client's `commandIsSafe`/`permissionReason` exactly:", '...', { toolsEnabled: true, finishActive: false, loopTurns: 57, cutOff: false, autoNudges: 0 })?.kind === 'dropped_tool_call', 'trailing colon mid-task still triggers dropped_tool_call nudge when finishActive is false');
ok(tm.unfinishedTurnNudge('Now let me edit lib.rs.', 'Now let me edit lib.rs.', { toolsEnabled: true, finishActive: false, loopTurns: 4, cutOff: false, autoNudges: 0 })?.kind === 'dropped_tool_call', 'forward-looking sentence ending in period triggers dropped_tool_call nudge');
ok(tm.unfinishedTurnNudge("Good — the duplicate is gone. Now let me see how `handle` is invoked and where the peer address can come from (hyper's `ConnectionInfo`).\n#### 4 tool calls", '...', { toolsEnabled: true, finishActive: true, loopTurns: 12, cutOff: false, autoNudges: 0 })?.kind === 'dropped_tool_call', 'fake #### N tool calls heading after intent triggers dropped_tool_call nudge');
ok(tm.unfinishedTurnNudge('My notes are up to date. Now read the accept loop.', '...', { toolsEnabled: true, finishActive: true, loopTurns: 5, cutOff: false, autoNudges: 0 })?.kind === 'dropped_tool_call', 'imperative "Now read..." mid-task triggers dropped_tool_call nudge');
ok(tm.unfinishedTurnNudge('', '<tool_call><function=read_file>', { toolsEnabled: true, finishActive: true, loopTurns: 1, cutOff: false, autoNudges: 0 })?.kind === 'malformed_tool', 'unparsed tool_call triggers malformed_tool nudge');
ok(tm.unfinishedTurnNudge('', '', { toolsEnabled: true, finishActive: true, loopTurns: 3, cutOff: false, autoNudges: 0 })?.kind === 'empty_mid_task', 'empty reply mid-task triggers empty_mid_task nudge');
ok(tm.unfinishedTurnNudge('All done, everything passed.', 'All done, everything passed.', { toolsEnabled: true, finishActive: true, loopTurns: 3, cutOff: false, autoNudges: 0 }) === null, 'complete normal reply does not trigger nudge');
ok(tm.unfinishedTurnNudge('Let me read the file:', 'Let me read the file:', { toolsEnabled: true, finishActive: true, loopTurns: 3, cutOff: false, autoNudges: 3 }) === null, 'auto-nudge stops at cap 3');
ok(tm.parseSessionsList([{ id: 'c1', title: 'hi' }]).length === 1 && tm.parseSessionsList({ sessions: [{ id: 'c2' }] }).length === 1 && tm.parseSessionsList(null).length === 0, 'parseSessionsList accepts array or {sessions}');
ok(tm.shouldAutoRollover({ autoRollover: true, cutOff: true, contextError: false, lastTimings: null, serverCtx: 41984, historyLen: 6, rolloversDone: 0, loopTurns: 3, hasToolCalls: false, canRollover: true }).trigger === true, 'cutOff triggers auto-rollover');
ok(tm.shouldAutoRollover({ autoRollover: true, cutOff: false, contextError: false, lastTimings: { prompt_n: 2000, cache_n: 34000, predicted_n: 2500 }, serverCtx: 41984, historyLen: 10, rolloversDone: 0, loopTurns: 5, hasToolCalls: true, canRollover: true }).trigger === true, 'proactive 90% usage mid-tool-loop triggers auto-rollover');
ok(tm.shouldAutoRollover({ autoRollover: true, cutOff: false, contextError: false, lastTimings: { prompt_n: 2000, cache_n: 34000, predicted_n: 2500 }, serverCtx: 41984, historyLen: 10, rolloversDone: 0, loopTurns: 1, hasToolCalls: false, canRollover: true }).trigger === false, 'proactive 90% does not hijack a finished non-tool reply');
ok(tm.shouldAutoRollover({ autoRollover: true, cutOff: true, contextError: false, lastTimings: null, serverCtx: 41984, historyLen: 4, rolloversDone: 1, loopTurns: 1, hasToolCalls: false, canRollover: true }).trigger === false, 'prevents immediate rollover loop on step 1 after rollover');
const rp = tm.buildRolloverPrompt([
  { role: 'user', content: 'Build features F1 through F6' },
  { role: 'assistant', content: 'Writing gate\n<tool_call>\n<function=read_file>\n<parameter=path>lib.rs</parameter>\n</function>\n</tool_call>' },
  { role: 'tool', content: '<tool_response>\nfn main() {}\n</tool_response>' }
], 'F1-F4 done, F5 in progress', 'Build features', 'c123', 'reply hit the context window limit');
ok(rp.includes('Build features F1 through F6') && rp.includes('read_file(lib.rs)') && rp.includes('pinned Notes are preserved'), 'buildRolloverPrompt carries original task, recent tool step, and notes cue');
const cuIdle = tm.formatCtxUsage(null, 40960, true);
ok(cuIdle.label === 'Ctx: 41.0k' && cuIdle.level === 'ok', 'formatCtxUsage shows context limit cleanly when idle');
const cuWarn = tm.formatCtxUsage({ prompt_n: 2000, cache_n: 29000, predicted_n: 2000 }, 40960, false);
ok(cuWarn.level === 'warn' && cuWarn.label.includes('81%') && /Auto-rollover OFF/.test(cuWarn.title), 'formatCtxUsage flags >=75% as warn');
const cuHigh = tm.formatCtxUsage({ prompt_n: 1000, cache_n: 36000, predicted_n: 1000 }, 40960, true);
ok(cuHigh.level === 'high' && cuHigh.pct === 93 && /Auto-rollover ON/.test(cuHigh.title), 'formatCtxUsage flags >=90% as high');
ok(ui.includes('data-effort="high"') && ui.includes("['off', 'low', 'medium', 'high']") && !ui.includes('data-effort="xhigh"'), 'Reasoning Depth menu and command palette include High effort and no X-High (STATUS 265)');
const imgHtml = tm.renderMediaCardsHtml('Generated HD photo (1920x1080) -> /v1/media/photo_1920x1080_a.png', null, false);
ok(/<article class="media-card"><img src="\/v1\/media\/photo_1920x1080_a\.png"/.test(imgHtml) && /width="1920" height="1080"/.test(imgHtml) && !/loading="lazy"/.test(imgHtml), 'live photo renders as crisp img card with natural aspect attrs');
const vidHtml = tm.renderMediaCardsHtml('Generated HD video -> /v1/media/clip_1280x720_b.mp4', null, true);
ok(/<video controls playsinline preload="metadata" loading="lazy" width="1280" height="720" src="\/v1\/media\/clip_1280x720_b\.mp4">/.test(vidHtml), 'saved video renders lazy-loaded video player with explicit dimensions');
ok(ui.includes("GPUs parked (media)"), 'Telemetry handles parked state distinctly');
const tgOpen = tm.toolGroupHtml([{ tc: { name: 'cmd', arguments: { command: 'dir' } }, state: 'done', out: 'ok' }]);
ok(/class="tool-group open"/.test(tgOpen) && /aria-expanded="true"/.test(tgOpen), 'toolGroupHtml defaults to open timeline with aria-expanded=true');
ok(ui.includes('border: none;'), 'borderless assistant canvas present');
// parallel read-only tool calls (STATUS 276): the off-switch, the set of side-effect-free tools, and the batched loop
ok(ui.includes('id="set-parallel-reads"') && ui.includes("localStorage.getItem('shadow_parallel_reads') === 'true'") && ui.includes("document.getElementById('set-parallel-reads').checked = parallelReadsOn;"), 'Parallel reads: an experimental settings toggle, default off, restored from localStorage on open');
ok(ui.includes("const PARALLEL_TOOLS = new Set(['web_search', 'web_fetch', 'memory_list'])") && ui.includes('function isParallelTool(name)') && ui.includes('for (let ti = 0; ti < toolCalls.length; ti++)') && ui.includes('result = await inflight.promises.shift()'), 'Parallel reads: PARALLEL_TOOLS + isParallelTool + the indexed loop taking each promise in call order');
const sm = /<script>([\s\S]*?)<\/script>/.exec(ui);
let jsOk = false;
try { new Function(sm[1]); jsOk = true; } catch (e) { console.log('JS syntax error:', e); }
ok(jsOk, 'main UI script compiles cleanly with zero JS syntax errors');
ok(ui.includes('executeLocalTool(tc.name, tc.arguments, stepSignal)'), 'sendMessage passes stepSignal into executeLocalTool');
ok(ui.includes('id="side-tab-projects"') && ui.includes('focusgroup="tablist nomemory"') && ui.includes('id="side-panel-projects" role="tabpanel" aria-labelledby="side-tab-projects" hidden="until-found"'), 'Sidebar Projects tablist and hidden=until-found panel are wired');
ok(ui.includes('dialog id="project-modal" closedby="any"') && ui.includes('dialog id="assign-project-modal" closedby="any"'), 'Native project creation and assignment dialogs are present');
const sampleProjChats = [
  { id: 'c1', title: 'Oldest task', ts: 100, project_id: 'p1', archived: false },
  { id: 'c2', title: 'Newest task', ts: 300, project_id: 'p1', archived: false },
  { id: 'c3', title: 'Middle task', ts: 200, project_id: 'p1', archived: false },
  { id: 'c4', title: 'Done archived', ts: 50, project_id: 'p1', archived: true },
  { id: 'c5', title: 'Other project', ts: 400, project_id: 'p2', archived: false }
];
const partP1 = tm.partitionProjectChats(sampleProjChats, 'p1', '');
ok(partP1.active.map(x => x.id).join(',') === 'c2,c3,c1', 'partitionProjectChats orders active project conversations newest to oldest');
ok(partP1.archived.map(x => x.id).join(',') === 'c4', 'partitionProjectChats separates archived conversations');
ok(tm.archiveOlderKeepCount(1) === 1 && tm.archiveOlderKeepCount(2) === 1 && tm.archiveOlderKeepCount(5) === 3, 'archiveOlderKeepCount keeps newest 1..3 and archives older chats');
const ktWrite = 'Strip `<tool_call>` and `</tool_call>` in UI.\n<tool_call>\n<function=write_file>\n<parameter=path>\nMainActivity.kt\n</parameter>\n<parameter=content>\nval re = Regex("<tool_call>[\\\\s\\\\S]*?</tool_call>")\n</parameter>\n</function>\n</tool_call>';
const ktCalls = tm.parseToolCallsFromText(ktWrite);
ok(ktCalls.length === 1 && ktCalls[0].name === 'write_file' && ktCalls[0].arguments.path === 'MainActivity.kt' && ktCalls[0].arguments.content.includes('</tool_call>'), 'parseToolCallsFromText preserves literal <tool_call>/</tool_call> inside written file content');
ok(tm.stripToolCalls(ktWrite) === 'Strip `<tool_call>` and `</tool_call>` in UI.', 'stripToolCalls strips real tool call while preserving prose tag mentions');
ok(tm.unfinishedTurnNudge('We strip `<tool_call>` tags cleanly.', 'We strip `<tool_call>` tags cleanly.', { toolsEnabled: true, finishActive: true, loopTurns: 3, cutOff: false, autoNudges: 0 }) === null, 'prose mentioning <tool_call> does not trigger false malformed_tool nudge');
const rExact = tm.resolveInitialRestore('c3', 'p1', sampleProjChats, [{ id: 'p1' }, { id: 'p2' }]);
ok(rExact.chatId === 'c3' && rExact.projectId === 'p1', 'resolveInitialRestore reopens the exact last conversation and its project');
const rProjFallback = tm.resolveInitialRestore('c_deleted', 'p1', sampleProjChats, [{ id: 'p1' }]);
ok(rProjFallback.chatId === 'c2' && rProjFallback.projectId === 'p1', 'resolveInitialRestore falls back to newest active chat in last project when saved chat is gone');
const rBlankInProj = tm.resolveInitialRestore('', 'p1', sampleProjChats, [{ id: 'p1' }]);
ok(rBlankInProj.chatId === null && rBlankInProj.projectId === 'p1', 'resolveInitialRestore preserves a blank new chat started inside a project');
const rFirstRun = tm.resolveInitialRestore(null, null, sampleProjChats, [{ id: 'p1' }, { id: 'p2' }]);
ok(rFirstRun.chatId === 'c5' && rFirstRun.projectId === 'p2', 'resolveInitialRestore opens newest active conversation on first run');
const sampleTools = [{ name: 'cmd' }, { name: 'finish' }, { name: 'pc_screenshot' }, { name: 'pc_mouse' }];
ok(tm.filterRequestTools(sampleTools, true, false).map(x => x.name).join(',') === 'cmd,finish', 'filterRequestTools hides pc_* tools when PC Control is OFF');
ok(tm.filterRequestTools(sampleTools, false, true).map(x => x.name).join(',') === 'cmd,pc_screenshot,pc_mouse', 'filterRequestTools exposes pc_* tools when PC Control is ON');
ok(ui.includes('id="pc-control-banner" role="status" aria-live="polite" hidden') && ui.includes('dialog id="pc-control-modal" closedby="any"'), 'PC Control takeover banner and confirmation dialog are present');
(async () => {
  const acPre = new AbortController();
  acPre.abort();
  let fetchCalled = false;
  const tfPre = factory({ ...st, fetch: async () => { fetchCalled = true; return { ok: true, json: async () => ({}) }; } });
  const rPre = await tfPre.executeLocalTool('cmd', { command: 'echo hi' }, acPre.signal);
  ok(rPre.aborted === true && rPre.is_error === true && !fetchCalled, 'executeLocalTool short-circuits when signal is already aborted');

  const acLive = new AbortController();
  let seenSignal = null;
  const tfLive = factory({
    ...st,
    fetch: (_url, opts) => new Promise((_resolve, reject) => {
      seenSignal = opts && opts.signal;
      seenSignal.addEventListener('abort', () => {
        const err = new Error('The user aborted a request.');
        err.name = 'AbortError';
        reject(err);
      });
    })
  });
  const pending = tfLive.executeLocalTool('cmd', { command: 'gradle' }, acLive.signal);
  acLive.abort();
  const rLive = await pending;
  ok(seenSignal === acLive.signal && rLive.aborted === true && rLive.is_error === true, 'executeLocalTool forwards AbortSignal to fetch and returns aborted=true on cancel');

  // ---- merge-on-save: the page and the phone sharing one conversation (mirrors ChatModel.kt persist())
  const M = (role, txt, extra) => Object.assign({ role, content: txt }, extra || {});
  const mkSaver = (server, pageHist, opts) => {
    opts = opts || {};
    const posts = [];
    const f = async (url, o) => {
      if (o && o.method === 'POST') { posts.push(JSON.parse(o.body)); return { ok: true, json: async () => ({ id: 's1' }) }; }
      if (opts.switchMidSave) { opts.switchMidSave(); }
      return server === null ? { ok: false, json: async () => ({}) } : { ok: true, json: async () => ({ history: JSON.parse(JSON.stringify(server)) }) };
    };
    const tm2 = factory({ ...st, history: pageHist.map(m => JSON.parse(JSON.stringify(m))),
      currentChatId: opts.newChat ? null : 's1',
      chats: opts.newChat ? [] : [{ id: 's1', title: 'x', ts: 1, n: pageHist.length }],
      projects: [], fetch: f, isGenerating: !!opts.generating, stepBusy: !!opts.busy });
    return { tm: tm2, posts };
  };

  // the phone chatted while the page was quiet: the page keeps the server's copy, adds nothing new, and ADOPTS the merged view
  const s1 = [M('user', 'q1'), M('assistant', 'a1'), M('user', 'q2'), M('assistant', 'a2'), M('user', 'from phone'), M('assistant', 'phone reply')];
  const c1 = mkSaver(s1, [M('user', 'q1'), M('assistant', 'a1'), M('user', 'q2'), M('assistant', 'a2')], {});
  await c1.tm.saveCurrent();
  ok(c1.posts.length === 1 && JSON.stringify(c1.posts[0].history) === JSON.stringify(s1), 'merge-on-save keeps the server copy whole when the page has nothing new (no rewrite, no duplicates)');
  ok(c1.tm.getChatId() === 's1' && c1.tm.getChats()[0].n === 6, 'merge-on-save updates the sidebar row with the merged count');

  // interleaved turns: both sides wrote after a shared start - the merge keeps the server's turns and appends only the page's new ones
  const s2 = [M('user', 'q1'), M('assistant', 'a1'), M('user', 'phone turn'), M('assistant', 'phone reply')];
  const c2 = mkSaver(s2, [M('user', 'q1'), M('assistant', 'a1'), M('user', 'page turn'), M('assistant', 'page reply')], {});
  await c2.tm.saveCurrent();
  ok(c2.posts[0].history.length === 6 && JSON.stringify(c2.posts[0].history.slice(0, 4)) === JSON.stringify(s2) &&
     c2.posts[0].history[4].content === 'page turn' && c2.posts[0].history[5].content === 'page reply',
     'merge-on-save appends only the page turns past the shared start, interleaving without duplicating the shared ones');
  ok(c2.tm.getHistory().length === 6 && c2.tm.getHistory()[2].content === 'phone turn', 'merge-on-save adopts the merged conversation into the page when the server held turns it lacked');

  // the page is ahead of the server (nothing to adopt): its own copy stays as it is, richer with its thinking
  const s3 = [M('user', 'q1'), M('assistant', 'a1')];
  const pageRich = [M('user', 'q1'), M('assistant', 'a1', { reasoning_content: 'page thinking' }), M('user', 'q2'), M('assistant', 'a2')];
  const c3 = mkSaver(s3, pageRich, {});
  await c3.tm.saveCurrent();
  ok(c3.posts[0].history.length === 4 && c3.posts[0].history[1].content === 'a1' && c3.tm.getHistory().length === 4 &&
     c3.tm.getHistory()[1].reasoning_content === 'page thinking', 'merge-on-save keeps the page own newer turns and does not adopt the shorter server copy');

  // a turn the phone saved comes back without its reasoning_content: comparing the thinking would duplicate the turn
  const s4 = [M('user', 'q1'), M('assistant', 'a1'), M('user', 'q2'), M('assistant', 'a2')];
  const c4 = mkSaver(s4, [M('user', 'q1'), M('assistant', 'a1', { reasoning_content: 'thinking the page kept' }), M('user', 'q2'), M('assistant', 'a2')], {});
  await c4.tm.saveCurrent();
  ok(c4.posts.length === 1 && c4.posts[0].history.length === 4 && JSON.stringify(c4.posts[0].history) === JSON.stringify(s4),
     'merge-on-save ignores reasoning_content when matching turns, so a phone-saved turn without thinking is not written twice');

  // a brand-new chat with no id yet posts the whole history and never GETs
  const c5 = mkSaver(null, [M('user', 'hello'), M('assistant', 'hi')], { newChat: true });
  await c5.tm.saveCurrent();
  ok(c5.posts.length === 1 && c5.posts[0].id === null && c5.posts[0].history.length === 2 && c5.tm.getChatId() === 's1',
     'a chat with no id posts its whole history and takes the id the server assigns');

  // a failed GET falls back to posting the page's whole history, the old behaviour
  const c6 = mkSaver(null, [M('user', 'q1'), M('assistant', 'a1')], {});
  await c6.tm.saveCurrent();
  ok(c6.posts[0].history.length === 2, 'merge-on-save falls back to the full post when the server GET fails');

  // adoption guards: a reply still streaming must not be stepped on by adopting mid-save
  const c7 = mkSaver(s1, [M('user', 'q1'), M('assistant', 'a1'), M('user', 'q2'), M('assistant', 'a2')], { generating: true });
  await c7.tm.saveCurrent();
  ok(c7.tm.getHistory().length === 4 && c7.posts[0].history.length === 6, 'merge-on-save still merges the post but does not adopt while a reply is streaming');
  const c8 = mkSaver(s1, [M('user', 'q1'), M('assistant', 'a1'), M('user', 'q2'), M('assistant', 'a2')], { busy: true });
  await c8.tm.saveCurrent();
  ok(c8.tm.getHistory().length === 4, 'merge-on-save does not adopt while awaiting tool approval');
  // the save openChat fires for the chat being left must not adopt into the chat just opened
  const c9 = mkSaver(s1, [M('user', 'q1'), M('assistant', 'a1'), M('user', 'q2'), M('assistant', 'a2')],
    { switchMidSave: () => { c9tmset(); } });
  const c9save = c9.tm.saveCurrent();
  function c9tmset() { c9.tm.setChatId('other-chat'); }
  await c9save;
  ok(c9.tm.getHistory().length === 4 && c9.posts[0].history.length === 6, "merge-on-save does not adopt into a chat the page switched away from mid-save (openChat's fire-and-forget save)");

  console.log(fails ? `${fails} FAILED` : 'all passed');
  process.exit(fails ? 1 : 0);
  // a tool call without its opening tags (STATUS 330): made-up text in the shapes seen in a saved chat
  {
    const run = { toolsEnabled: true, finishActive: false, loopTurns: 3, cutOff: false, autoNudges: 0 };
    const kind = raw => tm.unfinishedTurnNudge(raw, raw, run)?.kind || null;
    const head = '[Your notes so far - pinned, never shortened; change them with the notes tool]\n(More of these notes are in the vault: [[Overflow 1]])\n';
    const body = '<parameter name="append">\nfact one\n</parameter>\n</function>';
    const s1 = 'Checking the next thing:\n' + head + body, s2 = s1 + '\n</tool_call>';
    ok(kind(s1) === 'missing_open_tags' && kind(s2) === 'missing_open_tags', 'a notes call without its opening tags is retried, with or without </tool_call>');
    ok(tm.strayToolReply(s2) === 'Checking the next thing:\nfact one', 'its tags, the copied header and the vault line come out; the words stay');
    ok(kind('Saving.\n<parameter=append>\nfact\n</parameter>\n</function>\n</tool_call>') === 'missing_open_tags', 'the page\'s own tag style without <function= is retried too');
    ok(kind('The format ends like this:\n```\n</function>\n</tool_call>\n```') === null, 'closing tags inside a code fence are not a broken call');
    ok(kind('Close it with `</tool_call>` and that is all.') === null, 'a tag named in a sentence is not a broken call');
    ok(tm.strayToolReply('<tool_call>\n<function=notes>\n<parameter=append>\nx\n</parameter>\n</function>\n</tool_call>') === null, 'a well-formed call is left alone');
    const twice = tm.parseToolCallsFromText('<tool_call>\n<function=notes>\n<parameter=append>\n<parameter name="append">\nfact two\n</parameter>\n</function>\n</tool_call>');
    ok(twice.length === 1 && twice[0].arguments.append === 'fact two', 'a tag written twice in two styles is not saved as note text');
    const xml = tm.parseToolCallsFromText('<tool_call>\n<function=write_file>\n<parameter=content>\n<parameter name="speed">\n3\n</parameter>\n</function>\n</tool_call>');
    ok(xml.length === 1 && xml[0].arguments.content.startsWith('<parameter name="speed">'), 'a file that starts with an unrelated <parameter name=...> line keeps it');
    ok(tm.cleanToolTags('(link line)\n<parameter text>\nkept\n<parameter name="append">\nmore\n```\n<parameter=x>\n```') === '(link line)\nkept\nmore\n```\n<parameter=x>\n```', 'tag-only lines leave the notes, fenced ones stay');
    const before = tm.getNotes();
    tm.setNotes('<parameter text>\nold fact');
    const pinned = tm.withNotes([{ role: 'user', content: 'q' }])[0].content;
    ok(!pinned.includes('<parameter') && pinned.includes('old fact'), 'the pinned notes are sent without stray tags');
    tm.runNotesTool({ append: '<parameter name="append">\nnew fact\n</parameter>' });
    ok(tm.getNotes() === 'old fact\nnew fact', 'saving a note drops stray tags, the stored ones too');
    tm.setNotes(before);
    const hist = [{ role: 'user', content: 'go' }, { role: 'assistant', content: s2 }, { role: 'user', content: 'continue' }];
    const sent = tm.buildContextMessages(hist);
    ok(sent[1].content === 'Checking the next thing:\nfact one' && hist[1].content === s2, 'a saved broken call is resent cleaned; the saved chat is not changed');
  }
  console.log(fails ? `${fails} FAILED` : 'all passed');
  process.exit(fails ? 1 : 0);
})();
