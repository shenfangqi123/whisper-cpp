#!/usr/bin/env node
import { spawn } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { performance } from 'node:perf_hooks';

const whisperBin = process.env.WHISPER_BIN || './build/bin/whisper-server-ipc';
const model = process.env.MODEL || 'models/ggml-base.en.bin';
const filePath = process.env.FILE_PATH;
const requests = Number.parseInt(process.env.REQUESTS || '8', 10);
const responseFormat = process.env.RESPONSE_FORMAT || 'json';
const language = process.env.LANGUAGE || 'auto';

if (!filePath) {
  console.error('missing FILE_PATH env');
  process.exit(1);
}

const audio = readFileSync(filePath);
const child = spawn(whisperBin, ['-m', model], { stdio: ['pipe', 'pipe', 'inherit'] });

let stdoutBuf = Buffer.alloc(0);
const waiters = [];
child.stdout.on('data', (chunk) => {
  stdoutBuf = Buffer.concat([stdoutBuf, chunk]);
  drainWaiters();
});

function drainWaiters() {
  while (waiters.length > 0) {
    const waiter = waiters[0];
    const frame = readFrameIfReady();
    if (!frame) {
      return;
    }
    waiters.shift();
    waiter.resolve(frame);
  }
}

function readFrameIfReady() {
  if (stdoutBuf.length < 4) {
    return null;
  }
  const len = stdoutBuf.readUInt32LE(0);
  if (stdoutBuf.length < 4 + len) {
    return null;
  }
  const payload = stdoutBuf.subarray(4, 4 + len);
  stdoutBuf = stdoutBuf.subarray(4 + len);
  return payload;
}

function readFrame() {
  return new Promise((resolve) => {
    const frame = readFrameIfReady();
    if (frame) {
      resolve(frame);
      return;
    }
    waiters.push({ resolve });
  });
}

function frame(buf) {
  const header = Buffer.allocUnsafe(4);
  header.writeUInt32LE(buf.length, 0);
  return Buffer.concat([header, buf]);
}

function sendRequest(meta, audioBytes) {
  const metaBuf = Buffer.from(JSON.stringify(meta), 'utf8');
  child.stdin.write(frame(metaBuf));
  child.stdin.write(frame(audioBytes));
}

async function run() {
  const latencies = [];
  for (let i = 0; i < requests; i += 1) {
    const started = performance.now();
    sendRequest(
      {
        request_id: i + 1,
        op: 'infer',
        filename: filePath,
        response_format: responseFormat,
        language,
        temperature: 0.0,
      },
      audio,
    );

    const raw = await readFrame();
    const resp = JSON.parse(raw.toString('utf8'));
    const elapsedMs = performance.now() - started;
    latencies.push(elapsedMs);

    if (!resp.ok) {
      console.error(`request ${i + 1} failed:`, resp);
      break;
    }
    console.log(`request=${i + 1} ms=${elapsedMs.toFixed(1)} text_len=${(resp.text || '').length}`);
  }

  sendRequest({ op: 'shutdown' }, Buffer.alloc(0));
  await readFrame();
  child.stdin.end();

  const sum = latencies.reduce((a, b) => a + b, 0);
  const avg = latencies.length > 0 ? sum / latencies.length : 0;
  console.log(`done requests=${latencies.length} avg_ms=${avg.toFixed(1)}`);
}

run().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
