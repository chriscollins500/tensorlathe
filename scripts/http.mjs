import { createHash } from 'node:crypto';

export async function readBounded(response, maximum) {
  if (!response.ok || !response.body) throw new Error('HTTP ' + response.status);
  const stream = response.body.getReader();
  const parts = [];
  let size = 0;
  try {
    while (true) {
      const { value, done } = await stream.read();
      if (done) break;
      size += value.length;
      if (size > maximum) {
        await stream.cancel();
        throw new Error('Response exceeded the expected byte limit.');
      }
      parts.push(value);
    }
  } finally {
    stream.releaseLock();
  }
  return Buffer.concat(parts, size);
}

export async function assertResponseHash(response, record, status = 200) {
  if (response.status !== status || !response.body) throw new Error('HTTP ' + response.status);
  const stream = response.body.getReader();
  const hash = createHash('sha256');
  let size = 0;
  try {
    while (true) {
      const { value, done } = await stream.read();
      if (done) break;
      size += value.length;
      if (size > record.bytes) {
        await stream.cancel();
        throw new Error('Served size is larger than expected.');
      }
      hash.update(value);
    }
  } finally {
    stream.releaseLock();
  }
  if (size !== record.bytes || hash.digest('hex') !== record.sha256) {
    throw new Error('Served bytes differ from the build.');
  }
}
