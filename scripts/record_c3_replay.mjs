/** Render a generated replay to a local WebM and verify the browser can read it. */
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {mkdtemp, readFile, rm, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';

const [browserPath, htmlPath, outputPath, previewPath] = process.argv.slice(2);
assert(browserPath && htmlPath && outputPath, 'usage: record_c3_replay.mjs BROWSER INPUT.html OUTPUT.webm [PREVIEW.png]');
assert.equal(typeof WebSocket, 'function', 'Node requires the WebSocket API');
const documentHtml = await readFile(htmlPath, 'utf8');
const profile = await mkdtemp(join(tmpdir(), 'jungle-c3-record-'));
const browser = spawn(browserPath, [
  '--headless', '--disable-gpu', '--no-first-run', '--no-default-browser-check',
  '--disable-background-networking', '--disable-sync', '--remote-debugging-port=0',
  '--user-data-dir=' + profile, 'about:blank'
], {stdio: 'ignore', windowsHide: true});

async function retry(check) {
  for (let attempt = 0; attempt < 100; attempt++) {
    const answer = await check();
    if (answer) return answer;
    await delay(100);
  }
  throw new Error('Browser startup timed out');
}

let socket;
try {
  const port = await retry(async () => {
    try {
      return (await readFile(join(profile, 'DevToolsActivePort'), 'utf8')).split('\n')[0];
    } catch (error) {
      if (error.code !== 'ENOENT') throw error;
    }
  });
  const targets = await (await fetch('http://127.0.0.1:' + port + '/json/list')).json();
  socket = new WebSocket(targets.find(item => item.type === 'page').webSocketDebuggerUrl);
  await new Promise((open, fail) => {
    socket.addEventListener('open', open, {once:true});
    socket.addEventListener('error', fail, {once:true});
  });
  const inFlight = new Map(), pageErrors = [];
  let sequence = 0;
  socket.addEventListener('message', event => {
    const reply = JSON.parse(event.data);
    if (reply.method === 'Runtime.exceptionThrown') pageErrors.push(reply.params.exceptionDetails.text);
    const entry = inFlight.get(reply.id);
    if (!entry) return;
    inFlight.delete(reply.id);
    clearTimeout(entry.timer);
    if (reply.error) entry.reject(new Error(reply.error.message));
    else entry.resolve(reply.result);
  });
  function send(method, params = {}) {
    const id = ++sequence;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(method + ' timed out')), 45000);
      inFlight.set(id, {resolve, reject, timer});
      socket.send(JSON.stringify({id, method, params}));
    });
  }
  async function evaluate(expression) {
    const reply = await send('Runtime.evaluate', {expression, returnByValue:true, awaitPromise:true});
    if (reply.exceptionDetails) throw new Error(JSON.stringify(reply.exceptionDetails));
    return reply.result.value;
  }

  await send('Runtime.enable');
  const {frameTree} = await send('Page.getFrameTree');
  await send('Page.setDocumentContent', {frameId:frameTree.frame.id, html:documentHtml});
  const cases = await evaluate("document.querySelector('#case').options.length");
  assert.equal(cases, 2);
  assert.equal(await evaluate("document.querySelector('#stepText').textContent.startsWith('0 / ')"), true);
  await evaluate("document.querySelector('#step').value = '3'; document.querySelector('#step').dispatchEvent(new Event('input'))");
  assert.equal(await evaluate("document.querySelector('#stepText').textContent.startsWith('3 / ')"), true);
  if (previewPath) {
    const preview = await send('Page.captureScreenshot', {format:'png', captureBeyondViewport:true});
    await writeFile(previewPath, Buffer.from(preview.data, 'base64'));
  }
  const clip = await evaluate(`(async () => {
    const blob = await window.makeClip();
    const video = document.createElement('video');
    const dimensions = await new Promise((resolve, reject) => {
      video.onloadedmetadata = () => resolve([video.videoWidth, video.videoHeight]);
      video.onerror = () => reject(new Error('The recorded WebM could not be decoded'));
      video.src = URL.createObjectURL(blob);
    });
    const payload = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result.split(',')[1]);
      reader.onerror = reject;
      reader.readAsDataURL(blob);
    });
    return {dimensions, payload};
  })()`);
  assert.deepEqual(clip.dimensions, [1060,580]);
  assert.deepEqual(pageErrors, []);
  const payload = Buffer.from(clip.payload, 'base64');
  assert.equal(payload.subarray(0,4).toString('hex'), '1a45dfa3');
  assert(payload.length > 10000);
  await writeFile(outputPath, payload);
  console.log(JSON.stringify({cases, dimensions:clip.dimensions, bytes:payload.length, javascriptErrors:pageErrors}));
} finally {
  socket?.close();
  browser.kill();
  await delay(800);
  await rm(profile, {recursive:true, force:true, maxRetries:3}).catch(error => console.error(error.message));
}
