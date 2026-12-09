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
