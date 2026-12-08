// do the two harness failures exist against HEAD's page too? (they check page features the harness expects)
const { execSync } = require('child_process');
const head = execSync('git show HEAD:crates/shadowzero-serve/src/ui.rs', { encoding: 'latin1', maxBuffer: 40 * 1024 * 1024 });
const wt = require('fs').readFileSync('crates/shadowzero-serve/src/ui.rs', 'utf8');
for (const [name, s] of [['HEAD', head], ['worktree', wt]]) {
  console.log(name, 'set-collapse-tools:', s.includes('id="set-collapse-tools"'),
    '| border: none;:', s.includes('border: none;'),
    '| throb rule:', s.includes('.msg-row.assistant.working > .bubble, .tool-call-block.running { animation: throb'),
    '| collapseTools var:', s.includes('collapseTools'));
}
