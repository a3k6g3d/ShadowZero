// A stand-in for shadowzero serve, to check ab_selfctx.js's plumbing: a "model" that reads the files of the task in order, then answers.
//   node mock_server.js PORT
const http = require('http'), fs = require('fs');
const port = Number(process.argv[2] || 8099);
const tools = [
  { name: 'read_file', description: 'read a file', input_schema: { type: 'object', properties: { path: { type: 'string' } }, required: ['path'] } },
  { name: 'recall', description: 'recall', input_schema: { type: 'object', properties: { id: { type: 'integer' } } } },
  { name: 'finish', description: 'finish', input_schema: { type: 'object', properties: { done: { type: 'array' } } } },
  { name: 'cmd', description: 'cmd', input_schema: { type: 'object', properties: { command: { type: 'string' } } } },
];
let seenTools = null;
http.createServer((req, res) => {
  let body = '';
  req.on('data', d => body += d);
  req.on('end', () => {
    const send = (v, s) => { res.writeHead(s || 200, { 'content-type': 'application/json' }); res.end(JSON.stringify(v)); };
    if (req.url.startsWith('/v1/telemetry')) return send({ process: { n_ctx: 17408 } });
    if (req.url === '/v1/tools') return send(tools);
    if (req.url === '/v1/tools/execute') {
      const b = JSON.parse(body);
      if (b.name === 'read_file') { try { return send({ name: 'read_file', output: '(output #1)\n' + fs.readFileSync(b.arguments.path, 'utf8'), is_error: false }); } catch (e) { return send({ name: 'read_file', output: 'error: ' + e.message, is_error: true }); } }
      return send({ name: b.name, output: 'ok', is_error: false });
    }
    if (req.url === '/v1/chat/completions') {
      const b = JSON.parse(body);
      seenTools = (b.tools || []).map(t => t.name || (t.function && t.function.name));
      const msgs = b.messages;
      const task = msgs.find(m => m.role === 'user' && /Read these/.test(typeof m.content === 'string' ? m.content : ''));
      const files = task ? [...task.content.matchAll(/^\d+\. (J:\/\S+)$/gm)].map(m => m[1]) : [];
      const read = msgs.filter(m => m.role === 'assistant').length;   // one read a step (folding may hide some: good enough for plumbing)
      let content;
      const all = JSON.stringify(msgs);
      if (read < files.length) content = `Reading file ${read + 1}.\n<tool_call>\n<function=read_file>\n<parameter=path>\n${files[read]}\n</parameter>\n</function>\n</tool_call>`;
      else content = '1. 400\n2. 60\n3. 600\n4. 10\n5. 64\n6. 2';
      const prompt = Math.round(all.length / 3.2);
      res.writeHead(200, { 'content-type': 'text/event-stream' });
      const chunk = { choices: [{ index: 0, delta: { content }, finish_reason: null }] };
      res.write(`data: ${JSON.stringify(chunk)}\n\n`);
      const fin = { choices: [{ index: 0, delta: {}, finish_reason: 'stop' }], timings: { prompt_n: prompt, cache_n: 0, predicted_n: 40, predicted_ms: 500, prompt_ms: 300 } };
      res.end(`data: ${JSON.stringify(fin)}\n\ndata: [DONE]\n\n`);
      return;
    }
    send({ error: 'mock: ' + req.url }, 404);
  });
}).listen(port, '127.0.0.1', () => console.log('mock on ' + port));
