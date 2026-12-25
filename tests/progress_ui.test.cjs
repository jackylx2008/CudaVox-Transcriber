// Run the page script with a minimal DOM and the real polling/rendering functions.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

function element() {
  return {
    textContent: '', hidden: false, style: {}, attributes: {}, children: [],
    addEventListener() {}, setAttribute(name, value) { this.attributes[name] = value; },
    append(...items) { this.children.push(...items); },
    replaceChildren() { this.children = []; },
  };
}
const nodes = new Map();
const document = {
  querySelector(selector) {
    if (!nodes.has(selector)) nodes.set(selector, element());
    return nodes.get(selector);
  },
  querySelectorAll() { return []; },
  createElement: element,
};
const now = Date.now() / 1000;
let payload = {events: [], count: 2501, job: {running: true, asr: {
  phase: 'asr_loading', message: '正在加载 FunASR 模型', total: 825, completed: 0,
  started_at: now - 35, updated_at: now - 35,
}}};
let requestCount = 0, disconnected = false;
const context = vm.createContext({
  document, console, Date, AbortSignal,
  setTimeout() {}, setInterval() {},
  fetch: async () => {
    requestCount++;
    if (disconnected) throw new Error('network unavailable');
    return {ok: true, json: async () => JSON.parse(JSON.stringify(payload))};
  },
});
const html = fs.readFileSync(path.join(__dirname, '../web/index.html'), 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
vm.runInContext(script, context);

(async () => {
  await new Promise(setImmediate);
  // Opening/refeshing a page must poll immediately and recover from the snapshot,
  // even when its asr_start event is no longer in the log buffer.
  assert.equal(requestCount, 1);
  assert.equal(nodes.get('#asrbox').hidden, false);
  assert.match(nodes.get('#asrcount').textContent, /0\/825/);
  assert.match(nodes.get('#asrCurrent').textContent, /加载/);
  assert.match(nodes.get('#asrTiming').textContent, /35秒/);
  assert.equal(nodes.get('#run').hidden, true);

  payload.job.asr = {...payload.job.asr, phase: 'asr_segment', current: 18,
    completed: 17, percent: 2.1, current_started_at: now - 5,
    segment_start: 80, segment_end: 85, remaining_seconds: 300, updated_at: now};
  await vm.runInContext('pollProgress()', context);
  assert.match(nodes.get('#asrcount').textContent, /17\/825/);
  assert.match(nodes.get('#asrCurrent').textContent, /18\/825/);
  assert.match(nodes.get('#asrCurrent').textContent, /本片段已用/);
  assert.match(nodes.get('#asrTiming').textContent, /预计剩余/);
  assert.equal(nodes.get('#asrProgress').attributes['aria-valuenow'], '2.1');

  disconnected = true;
  await vm.runInContext('pollProgress()', context);
  vm.runInContext('renderAsr()', context);
  assert.match(nodes.get('#asrHint').textContent, /重新连接/);

  disconnected = false;
  payload.job.running = false;
  payload.job.error = 'model inference failed';
  await vm.runInContext('pollProgress()', context);
  assert.match(nodes.get('#status').textContent, /处理失败：model inference failed/);
  assert.match(nodes.get('#asrCurrent').textContent, /已中断/);
  assert.equal(nodes.get('#run').hidden, false);
  assert.equal(nodes.get('#stopJob').hidden, true);

  payload.job = {running:false, done:1, total:1, ai_warning:'本地 AI 推理等待超过 300 秒'};
  await vm.runInContext('pollProgress()', context);
  assert.match(nodes.get('#status').textContent, /转写完成.*1\/1.*本地 AI.*300 秒/);

  // A later job can reset the server cursor and must clear the previous ASR box.
  payload = {events: [], count: 0, job: {running: true, stage: '正在识别说话人', asr: {}}};
  await vm.runInContext('pollProgress()', context);
  assert.equal(nodes.get('#asrbox').hidden, true);
  assert.equal(vm.runInContext('cursor', context), 0);
  console.log('PASS: refresh recovery, loading, current segment, ETA, reconnect, errors, new job reset');
})().catch(error => { console.error(error); process.exitCode = 1; });
