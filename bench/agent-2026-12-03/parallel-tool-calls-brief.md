# Handoff brief: run independent read-only tool calls in parallel

For Claude Code. Repo `J:\ShadowZero`, branch `main`, HEAD `1df7cbb`.
The working tree already carries OTHER agents' uncommitted edits (ui.rs +315/-44,
engine.rs, orchestrator.rs and more). Commit ONLY your own hunks
(`git diff -U0 -- <file> | git apply --cached --unidiff-zero`); never stash/reset/switch.
`shadowzero.exe` (PID 30940) and `shadowzero-ui.exe` (PID 21968) are RUNNING on port 8081:
the page and engine you change cannot be tested by rebuilding `target\release`
(the exe is locked). Build into `CARGO_TARGET_DIR=target-dev cargo build --release -p shadowzero-serve`
and run a test server on its own port (8091/8092/8095) to exercise the page.

## The problem
The chat page (`crates/shadowzero-serve/src/ui.rs`, the served JS) drives the agent loop.
Tool calls from one assistant reply run **strictly one at a time**:
`for (const tc of toolCalls)` at **ui.rs:5934**, each `await`-ed at **5973**
(`executeLocalTool` → `executeLocalToolRemote` **4732** → `fetch /v1/tools/execute` **4743**).
The server runs one invocation per POST (`lib.rs:1400-1449`, `spawn_blocking` 1428).
So two `web_search`es or three `read_file`s cost 2-3x the wall time they need.
Every other harness (Codex, Gemini CLI, opencode, Claude Code) runs independent
read-only calls concurrently. This is the cheapest real speed win for the agent itself.

## What to change
In the loop (ui.rs:5934-6038), instead of awaiting each call, run a **batch** of
consecutive *side-effect-free* calls concurrently with `Promise.all`, then finalize
their cards and push their `tool_response` history entries **in the model's own call
order** (not completion order), so the toollog ids and history stay aligned.

- Side-effect-free set = `READ_ONLY_TOOLS` (ui.rs:8163: `read_file, grep, glob, recall,
  search, note_read, note_search`) **plus** `web_search`, `web_fetch`, `memory_list`.
  Add these to the safe set (they have no local mutation).
- Everything that mutates stays sequential and breaks the batch:
  `write_file, edit_file, replace_lines, cmd, notes, note_write, memory_save/forget,
  collapse, mcp__*` (MCP can be anything), `finish`, `pc_screenshot` (vision/image),
  `generate_photo/video`.
- Keep the per-call bookkeeping that exists today, applied in call order after the batch
  resolves: the duplicate-call note (`callCounts`, 5992-5999), the read treadmill
  (`readOnlyStreak`/`treadmillNote` 5995-5997), `memory_` reload (6000), card state
  (done/error/denied 6002-6006), media cards (6009-6018), and the `history.push` of each
  `<tool_response>` (6022-6036, incl. the `pc_screenshot` image branch).
- Interrupt: today an interrupt before a call marks it "Skipped" (5955-5965) and one
  mid-flight marks "Stopped" (5977-5989). For a parallel batch, on `interruptPending ||
  stepSignal.aborted` abort the in-flight fetches (pass `stepSignal` to each, as 5973
  already does), mark every not-yet-resolved card "Skipped"/"Stopped", and push a
  matching tool_response for EACH call in the batch in order (the model must see one
  response per tool_call, never fewer — the engine pairs them by index).
- `finish` (5936-5943) and a refused `finish` (5969) stay handled first, unchanged.

## Guardrails
- toollog ids: the server assigns them with an atomic counter
  (`orchestrator.rs` toollog `NEXT.fetch_add` ~201), so concurrent calls get distinct
  ids automatically — no collision. The only ordering that matters is the **history push
  order** matching the model's call order; do not push in completion order.
- Off switch: gate the parallel path behind a page setting / env so it can be turned off
  (mirror the existing toggles near `set-self-ctx` ui.rs:1653). Default ON is fine for
  read-only, but it must be killable.
- `--exact` is a CPU-reference rule and does not apply here (this is the page, not a
  kernel), but do not change what a tool returns — only when it runs.
- Fidelity for any engine-side follow-up: `tools/needle_test.py`, `tools/long_agree.py`,
  `tools/quality_test.py`.

## Test
`tools/test_ui_logic.js` exercises page functions (`executeLocalToolRemote`,
`readOnlyStreak` are in its list at line 13) but is currently BROKEN at
`snapshotsUsed is not defined` from other agents' uncommitted page work — fix or skip
that case, add a new case that feeds a batch of 3 read-only calls + 1 `cmd` and asserts:
the 3 read-only run concurrently, the `cmd` runs after them alone, and the 4
`tool_response` entries are pushed in call order. Then run it on a target-dev server.

## Follow-ups in the same area (do these only after the parallel change lands and is measured)
- File-state carry-forward on fold (Pi/Roo/Claude): our Stage-2 fold (engine.rs:2431,
  mechanical 140/160-char head truncation 2472/2479, tool NAMES only 2476, 12-bullet cap
  2496) keeps zero file paths. Mechanically track touched file paths per turn group and
  append them to the fold bullet (no LLM, cheap).
- Pi-style LLM merge for the rolling summary (the 12-bullet cap silently drops the oldest
  forever, engine.rs:2496): an LLM merge pass on fold keeps more but costs GPU tokens —
  bench before adopting.

Full research write-up: vault note [[Agent runtime borrow ideas]].
