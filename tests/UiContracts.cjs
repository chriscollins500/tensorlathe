const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const ui = path.resolve(__dirname, "../src/Converter.Desktop/ui");
const html = fs.readFileSync(path.join(ui, "index.html"), "utf8");
const script = fs.readFileSync(path.join(ui, "app.js"), "utf8");
const ids = new Set([...html.matchAll(/\bid="([^"]+)"/g)].map(match => match[1]));

class Element {
  constructor() {
    this.children = [];
    this.listeners = {};
    this.fields = {};
    this.dataset = {};
    this.classList = { toggle() {} };
    this.value = "";
  }
  get childElementCount() { return this.children.length; }
  addEventListener(type, action) { this.listeners[type] = action; }
  replaceChildren() { this.children.length = 0; }
  append(...elements) { this.children.push(...elements); }
  contains(other) { return this.children.includes(other); }
  setAttribute(name, value) { this.fields[name] = String(value); }
  focus() {}
}

const elements = new Map([...ids].map(id => [id, new Element()]));
const document = {
  getElementById(id) { assert.ok(elements.has(id), `Missing control ${id}`); return elements.get(id); },
  createElement() { return new Element(); },
  querySelectorAll() { return []; },
  addEventListener() {},
};
const ports = [];
const replies = [];
const bridge = { addEventListener(_name, receive) { replies.push(receive); }, postMessage(message) { ports.push(message); } };
const context = vm.createContext({ window: { chrome: { webview: bridge } }, document, setTimeout() {}, clearTimeout() {} });
vm.runInContext(script, context, { filename: "app.js" });
const run = source => vm.runInContext(source, context);
const data = source => JSON.parse(run(`JSON.stringify(${source})`));

const fixture = {
  source: { path: "D:\\models\\reference.safetensors", kind: "Vae", architecture: "sdxl", container: "Safetensors",
    sourceBytes: 4294967296, tensorCount: 2, shards: 1, targets: [
      { format: "Float16", label: "FP16", available: true, estimatedBytes: 2000000000 },
      { format: "BFloat16", label: "BF16", available: true, estimatedBytes: 2000000000 },
      { format: "Q4_K", label: "Q4_K", available: false, reason: "Unsupported VAE packing" }],
    tensors: [{ name: "decoder.conv", dtype: "F32", bytes: 4999 }] },
  destination: "D:\\exports", recipes: [], history: [], runtimeEvaluationAvailable: true,
};
context.fixture = fixture;
assert.equal(ports[0].command, "ready");
replies[0]({ data: { id: ports[0].id, result: fixture } });
run("applyWorkspace(fixture)");
assert.equal(elements.get("source-kind").textContent, "VAE · sdxl · Safetensors");
assert.equal(elements.get("options").children.length, 2);
assert.match(elements.get("unavailable-list").children[0].textContent, /Unsupported VAE packing/);

const initial = data("draft()");
run(`selectedTensor = "decoder.conv"; byId("intent").value = "FP16 under 2 GiB, quick, preserve selected tensor"; applyIntent()`);
const combined = data("draft()");
assert.equal(combined.target, "Float16");
assert.equal(combined.depth, "Quick");
assert.equal(combined.maximumBytes, 2147483648);
assert.deepEqual(combined.preserve, ["decoder.conv"]);
assert.equal(elements.get("undo-intent").hidden, false);

assert.throws(() => run(`byId("intent").value = "Q4_K under 1 GiB"; applyIntent()`), /unavailable/);
assert.deepEqual(data("draft()"), combined);
assert.throws(() => run(`interpretGoal("FP16 and BF16", state.source.targets, null)`), /one exact format/);
assert.throws(() => run(`interpretGoal("preserve selected", state.source.targets, null)`), /Select a tensor/);

awaitUndo().catch(error => { process.exitCode = 1; console.error(error); });

async function awaitUndo() {
  await elements.get("undo-intent").listeners.click({});
  assert.deepEqual(data("draft()"), initial);
  run(`restoreRequest({ target:"Auto", destination:"D:\\\\exports\\\\resume-this", device:"Cuda", depth:"Deep",
    maximumBytes:1200000000, preserve:["decoder."], allowRequantization:false }, false)`);
  assert.equal(data("draft()").exportName, "resume-this");
  assert.equal(data("draft()").maximumBytes, 1200000000);
  run(`state.pendingJob = { source: fixture.source.path, destination: "D:\\\\exports\\\\resume-this" }; renderControls()`);
  assert.equal(elements.get("run").textContent, "Resume");
  run(`renderCandidates([{format:"Float16",outputBytes:10000,relativeRmse:0.03,sharedTensors:2}])`);
  assert.equal(elements.get("candidate-scores").hidden, false);
  assert.match(elements.get("candidate-list").children[1].children[1].textContent, /3.000%/);
  run(`selectFormat("Float16")`);
  assert.equal(data("draft()").target, "Float16");
  assert.equal(data("draft()").maximumBytes, null);
  assert.equal(data("draft()").gpuFit, null);
  const gpuFit = { maximumVramBytes: 12 * 1024 ** 3, width: 768, height: 1024, lowDisk: true };
  context.gpuFit = gpuFit;
  run(`restoreRequest({ target:"Auto", destination:"D:\\\\exports\\\\gpu-test", device:"Auto", depth:"Fidelity", gpuFit }, false)`);
  assert.deepEqual(data("draft()").gpuFit, gpuFit);
  const importedFit = { ...gpuFit, sampling: { steps: 50, guidance: 4, sampler: "euler", scheduler: "simple",
    auraFlowShift: 3.1, negativePrompt: "workflow negative" }, trialRecipes: ["int8-tuned", "w6a8-tuned"] };
  context.importedFit = importedFit;
  run(`restoreRequest({ target:"Auto", destination:"gpu-stock", device:"Auto", depth:"Fidelity", gpuFit:importedFit }, false)`);
  assert.deepEqual(data("draft()").gpuFit, importedFit);
  run(`restoreRequest({ target:"Int8ConvRot", destination:"native-matmul", device:"Cpu",
    depth:"Deep", fullPrecisionMatmul:["*"] }, false); renderControls()`);
  assert.equal(elements.get("float-matmul-label").hidden, false);
  assert.deepEqual(data("draft()").fullPrecisionMatmul, ["*"]);
  run(`byId("depth").value = "Fidelity"; renderControls()`);
  assert.equal(elements.get("float-matmul-label").hidden, true);
  assert.equal(data("draft()").fullPrecisionMatmul, null);
  run(`restoreRequest({ target:"Auto", destination:"gpu-test", device:"Auto", depth:"Fidelity", gpuFit }, false)`);
  run('byId("low-disk-fit").checked = false');
  assert.equal(data("draft()").gpuFit.lowDisk, false);
  run('byId("low-disk-fit").checked = true');
  assert.equal(data("draft()").maximumBytes, null);
  assert.equal(data("draft()").target, "Auto");
  run(`setMode("exact")`);
  assert.equal(data("draft()").gpuFit, null);
  assert.equal(data("draft()").target, "Float16");
  run(`setMode("budget"); setBudget(2); setMode("fit")`);
  assert.equal(data("draft()").maximumBytes, null);
  assert.deepEqual(data("draft()").gpuFit, gpuFit);
  context.videoComparison = { workload: { width: 512, height: 288, frames: 17, steps: 20 }, performance: {
    source: { seconds: 45, peak_allocated_bytes: 10 * 1024 ** 3, sampled_device_used_bytes: 12 * 1024 ** 3 },
    export: { seconds: 27, peak_allocated_bytes: 7 * 1024 ** 3, sampled_device_used_bytes: 9 * 1024 ** 3 }
  } };
  const video = data("runtimePerformance(videoComparison)");
  assert.match(video.children[0].textContent, /512 × 288.*17 frames.*20 steps/);
  assert.equal(video.children[2].children[0].children[2].textContent, "27.00 s");
  context.isolatedComparison = { width: 384, height: 320, steps: 8, isolated_arms: {
    source: { seconds: 252.83, reserve_gpu_bytes: 3 * 1024 ** 3, peak_reserved_bytes: 19 * 1024 ** 3 },
    export: { seconds: 59.55, reserve_gpu_bytes: 3 * 1024 ** 3, peak_reserved_bytes: 19.5 * 1024 ** 3 }
  } };
  const isolated = data("runtimePerformance(isolatedComparison)");
  assert.equal(isolated.children[2].children[0].children[2].textContent, "59.55 s");
  assert.equal(isolated.children[2].children[2].children[2].textContent, "3.00 GiB");
  console.log("PASS source-specific controls, composed intent, invalid action atomicity, undo, shared evidence, and resume binding");
  console.log("PASS Manual format selection, GPU workload restore, and separate size and GPU limits");
  console.log("PASS native video and isolated Qwen performance display");
  console.log("Control-level replay for exact format, budget, quick search, and one selected pin: one goal submission plus selection; the separate-control sequence requires four setting changes.");
}
