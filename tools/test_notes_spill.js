// The pinned notes that would pass their limit move to the vault instead of being refused (STATUS 267), run on the page's own code: node tools/test_notes_spill.js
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
const src = ['hasVault', 'notesOverflow', 'cleanToolTags', 'findToolCallSpans', 'notesChange', 'notesSplit', 'spillNotes', 'runNotesTool', 'executeLocalTool', 'executeLocalToolRemote'].map(grab).join('\n');
const factory = new Function('state', `
  const NOTES_MAX = 6000;
  let availableTools = state.tools;
  let currentProjectId = null;
  let currentChatId = 'chat-abcd1234';
  let scratchpad = state.notes;
  let notesPrev = '';
  const history = [];
  const chatTitle = () => 'Research chat';
  const renderNotes = () => {};
  const saveCurrent = () => { state.saves++; };
  const fetch = state.fetch;
  ${src}
  return { runNotesTool, executeLocalTool, notesSplit, getNotes: () => scratchpad, getPrev: () => notesPrev };
`);
let fails = 0;
const ok = (c, m) => { if (!c) { fails++; console.log('FAIL:', m); } else console.log('ok:  ', m); };
const line = (n, c = 'x') => `line ${n} ` + c.repeat(70);
const lines = (a, b) => Array.from({ length: b - a + 1 }, (_, i) => line(a + i)).join('\n');
const split = factory({ tools: [], notes: '', fetch: null, saves: 0 }).notesSplit;

(async () => {
  // ---- the pure part
  const text = '## Plan\n- step one\n- step two\n\n## Research\n' + lines(1, 20);   // about 1,700 characters
  const head = split(text, 1000, false, 'Notes overflow 2026-12');
  ok(head && head.kept.length <= 1000 && head.kept.startsWith('(More of these notes are in the vault: [[Notes overflow 2026-12]])'), 'a growing note keeps at most the limit and starts with the link line');
  ok(head.kept.includes('line 20 ') && !head.kept.includes('line 1 ') && head.moved.startsWith('## Plan'), 'the oldest blocks move and the newest line stays');
  ok(head.kept.length + head.moved.length >= text.length - 40, 'nothing is lost: what stays and what moved add up to the text (plus the link line)');
  const tail = split(text, 1000, true, 'Notes overflow 2026-12');
  ok(tail.kept.startsWith('## Plan') && tail.kept.endsWith('[[Notes overflow 2026-12]])') && tail.moved.includes('line 20 ') && !tail.moved.includes('step one'), 'a rewrite keeps its first blocks and moves the last ones');
  const again = split(head.kept + '\n' + lines(21, 30), 1000, false, 'Notes overflow 2026-12');
  ok((again.kept.match(/More of these notes are in the vault/g) || []).length === 1 && !again.moved.includes('More of these notes'), 'the link line is not doubled and does not move itself');
  const huge = split('y'.repeat(5000), 1000, false, 'N');
  ok(huge.moved === 'y'.repeat(5000) && huge.kept === '(More of these notes are in the vault: [[N]])', 'one block longer than the limit moves whole');
  ok(split('short', 1000, false, 'N') === null || split('short', 1000, false, 'N').moved === '', 'nothing to move is not a move');

  // ---- through the tool: the vault write, the notes, the message
  const calls = [];
  const good = async (url, opts) => { const b = JSON.parse(opts.body); calls.push(b); return { ok: true, json: async () => ({ name: b.name, output: 'Wrote note', is_error: false }) }; };
  const st = { tools: [{ name: 'note_write' }], notes: '## Plan\n- finish the report\n\n## Findings\n' + lines(1, 60), fetch: good, saves: 0 };
  const t = factory(st);
  const before = t.getNotes();
  const r = await t.executeLocalTool('notes', { append: lines(61, 90) }, null);
  ok(!r.is_error && r.output.startsWith('Notes saved') && r.output.includes('moved to the vault note [[Notes overflow ') && r.output.includes('note_read'), 'an append over the limit is saved and says what moved and where');
  ok(t.getNotes().length <= 6000 && t.getNotes().includes('line 90 ') && t.getNotes().includes('[[Notes overflow '), 'the notes fit, keep the newest lines and carry the link');
  ok(calls.length === 1 && calls[0].name === 'note_write' && calls[0].arguments.path === 'Notes overflow - Research chat 1234' && calls[0].arguments.mode === 'append' && calls[0].arguments.text.includes('(moved from the pinned notes)') && calls[0].arguments.text.includes('finish the report'), 'one note_write append, to the chat\'s own overflow note, with a dated heading and the oldest blocks');
  ok(t.getPrev() === before && st.saves === 1, 'the notes before the change are kept for restore and the chat is saved');
  // a change that fits does not touch the vault
  calls.length = 0;
  const small = await t.executeLocalTool('notes', { append: 'one more fact' }, null);
  ok(!small.is_error && calls.length === 0 && t.getNotes().endsWith('one more fact'), 'a change that fits writes nothing to the vault');
  // a rewrite loses its last blocks, not its plan
  const rw = await t.executeLocalTool('notes', { text: '## Plan\n- new plan\n\n' + lines(1, 90), force: true }, null);
  ok(!rw.is_error && rw.output.includes('the last ') && t.getNotes().startsWith('## Plan\n- new plan'), 'a rewrite over the limit moves its last blocks and keeps the plan');

  // ---- the vault write fails: nothing changes and the old refusal is given with the reason
  const bad = async () => ({ ok: true, json: async () => ({ name: 'note_write', output: 'error: the note is too long', is_error: true }) });
  const t2 = factory({ tools: [{ name: 'note_write' }], notes: lines(1, 70), fetch: bad, saves: 0 });
  const keep = t2.getNotes();
  const f = await t2.executeLocalTool('notes', { append: lines(71, 100) }, null);
  ok(f.is_error && t2.getNotes() === keep && f.output.includes('nothing was saved') && f.output.includes('Moving the overflow to the vault failed: error: the note is too long'), 'a failed vault write leaves the notes as they were and refuses with the reason');

  // ---- no vault: refused as before
  const t3 = factory({ tools: [], notes: lines(1, 70), fetch: good, saves: 0 });
  const n = await t3.executeLocalTool('notes', { append: lines(71, 100) }, null);
  ok(n.is_error && n.output.includes('Shorten them') && t3.getNotes() === lines(1, 70), 'without the vault an over-long save is refused and the notes kept');

  console.log(fails ? `\n${fails} FAILED` : '\nall passed');
  process.exit(fails ? 1 : 0);
})();
