const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const ui = process.argv[2] ? path.resolve(process.argv[2]) : path.resolve(__dirname, "../src/Converter.Desktop/ui");
const html = fs.readFileSync(path.join(ui, "index.html"), "utf8");
const script = fs.readFileSync(path.join(ui, "app.js"), "utf8");
const ids = new Set([...html.matchAll(/\bid="([^"]+)"/g)].map(match => match[1]));

class Element {
  constructor() {
    this.children = [];
    this.listeners = {};
    this.fields = {};
    this.dataset = {};
    this.selectors = new Map();
    this.classList = { toggle() {} };
    this.value = "";
  }
  get childElementCount() { return this.children.length; }
  get selectedOptions() { return [this.querySelector(`[value="${this.value}"]`)]; }
  addEventListener(type, action) { this.listeners[type] = action; }
  replaceChildren() { this.children.length = 0; }
  append(...elements) { this.children.push(...elements); }
  contains(other) { return this.children.includes(other); }
  setAttribute(name, value) { this.fields[name] = String(value); }
  removeAttribute(name) { delete this.fields[name]; }
  querySelector(selector) {
    if (!this.selectors.has(selector)) this.selectors.set(selector, new Element());
    return this.selectors.get(selector);
  }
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

function checkSourceWarnings() {
  const display = elements.get("source-warnings");
  assert.ok(display, "Show source inspection warnings in the workbench");
  assert.equal(display.hidden, true);
  const messages = ["ComfyUI may ignore the FP8 scale. Keep patch_embedding.weight in FP16.",
    "<img src=x onerror=alert(1)>"];
  context.packed = { ...fixture, sourceRevision: 20, source: {
    ...fixture.source, path: "D:/models/packed.safetensors", kind: "DiffusionModel", alreadyQuantized: true,
    warnings: messages, targets: [{ format: "Q4_K", label: "Q4_K", available: true, estimatedBytes: 2000000000 }]
  } };
  run("applyWorkspace(packed)");
  assert.equal(display.hidden, false);
  assert.equal(display.textContent, messages.join("\n"));
  assert.equal(display.innerHTML, undefined);
  assert.ok(!elements.get("notice-text").textContent);
  run('setMode("exact"); selectFormat("Q4_K"); state.plan = {}; renderControls()');
  assert.equal(data("draft()").target, "Q4_K");
  assert.equal(elements.get("run").disabled, true);
  run('byId("requantize").checked = true; renderControls()');
  assert.equal(elements.get("run").disabled, false);
  assert.equal(display.hidden, false);

  const invalidate = sourceRevision => replies[0]({ data: { eventName: "sourceChanged", sourceRevision, data: "Reload" } });
  invalidate(20);
  assert.equal(display.hidden, true);
  assert.equal(display.textContent, "");
  run("applyWorkspace(packed)");
  assert.equal(display.hidden, true);
  run('applyWorkspace({ ...packed, sourceRevision: 21, source: { ...packed.source, warnings: ["Rechecked"] } })');
  invalidate(20);
  run("applyWorkspace(packed)");
  assert.equal(display.textContent, "Rechecked");
  run("applyWorkspace({ ...packed, sourceRevision: 21, sourceChanged: true })");
  assert.equal(display.hidden, true);
  run("applyWorkspace({ ...packed, sourceRevision: 22 }); applyWorkspace(fixture); notice('')");
  assert.equal(display.hidden, true);
  assert.equal(display.textContent, "");
  console.log("PASS source warnings are text, stay advisory, and follow the current inspection");
}
checkSourceWarnings();

function checkVaeEvidence() {
  const trial = { format: "BFloat16", sourceSha256: "a".repeat(64), artifactSha256: "b".repeat(64),
    runtime: "ComfyUI 0.48.2", device: "NVIDIA GeForce RTX 3090", tested: 10, identical: 10, otherContextsDiffer: true };
  const options = elements.get("options");
  const picker = elements.get("destination-app");
  const row = format => options.children.find(item => item.dataset.format === format);
  const note = format => row(format)?.children.find(el => el.dataset.vaeTrial)?.textContent;
  const notes = () => options.children.flatMap(item => item.children.filter(el => el.dataset.vaeTrial));
  const load = (sample, changes = {}) => {
    context.sample = { ...fixture, source: { ...fixture.source, vaePrecisionEvidence: sample, ...changes } };
    run("applyWorkspace(sample)");
  };
  const destination = id => {
    picker.value = id;
    picker.listeners.change();
  };
  load(trial);
  assert.equal(notes().length, 1);
  assert.equal(note("Float16"), undefined);
  assert.match(note("BFloat16"), /10 of 10 test images matched exactly.*ComfyUI 0\.48\.2.*RTX 3090.*CPU comparison showed differences/);
  assert.equal(data("draft()").target, "Float16");
  assert.equal(row("Float16").fields["aria-pressed"], "true");
  picker.options = [new Element(), ...["comfyUi", "forge"].map(value => ({ value, parentElement: {} }))];
  run(`state.source.appCompatibility = {
    comfyUi: { name: "ComfyUI", formats: { BFloat16: {status: "conditional", reason: "Use the matching loader."} } },
    forge: { name: "Forge", formats: { BFloat16: {status: "unsupported"} } }
  }`);
  destination("comfyUi");
  assert.equal(notes().length, 1);
  assert.equal(row("BFloat16").children[0].children[0].dataset.compatibility, "conditional");
  assert.ok(row("BFloat16").children.some(el => el.textContent === "Use the matching loader."));
  destination("forge");
  assert.equal(notes().length, 0);
  assert.equal(row("BFloat16").children[0].children[0].dataset.compatibility, "unsupported");
  assert.ok(!row("BFloat16").disabled);
  run('selectFormat("BFloat16")');
  assert.equal(data("draft()").target, "BFloat16");
  assert.equal(notes().length, 0);
  destination("");
  assert.equal(notes().length, 1);
  run('state.pins.add("decoder."); schedulePlan()');
  assert.equal(notes().length, 0);
  run('state.pins.clear(); schedulePlan()');
  assert.equal(notes().length, 1);
  run('setMode("budget")');
  assert.equal(notes().length, 0);
  run('setMode("exact")');
  assert.equal(notes().length, 1);
  replies[0]({ data: { eventName: "sourceChanged", data: "Reload the source" } });
  assert.equal(notes().length, 0);
  const fp16 = { ...trial, format: "Float16", otherContextsDiffer: false };
  load(fp16, { path: "D:/models/b.safetensors" });
  assert.match(note("Float16"), /10 of 10.*Other setups/);
  assert.doesNotMatch(note("Float16"), /CPU comparison/);
  assert.equal(note("BFloat16"), undefined);
  run('state.source.tensors[0] = { name: "decoder.conv.weight", dtype: "F32", bytes: 4096 }; selectFormat("Float16")');
  const rounding = elements.get("vae-rounding");
  for (const value of ["guard", "adaptive", "standard"]) {
    rounding.value = value;
    rounding.listeners.change();
    assert.equal(notes().length, value === "standard" ? 1 : 0);
  }
  load(null, { path: "D:/models/b.safetensors" });
  assert.equal(notes().length, 0);
  load(fp16, { kind: "Checkpoint" });
  assert.equal(notes().length, 0);
  load(fp16, { targets: fixture.source.targets.map(t => t.format === "Float16" ? { ...t, available: false } : t) });
  assert.equal(notes().length, 0);
  for (const change of [{ identical: 9 }, { tested: 0, identical: 0 }, { artifactSha256: "a".repeat(64) },
                         { sourceSha256: "unbound" }, { runtime: "" }, { device: null }]) {
    load({ ...trial, ...change });
    assert.equal(notes().length, 0);
  }
  delete picker.options;
  run("applyWorkspace(fixture)");
  console.log("PASS exact VAE trial evidence, limited context, app compatibility, pins and stale sources");
}
checkVaeEvidence();

function checkStageEvidence() {
  const picker = elements.get("destination-app");
  const notes = () => elements.get("options").children.flatMap(row => row.children.filter(el => el.dataset.stageTrial));
  for (const [architecture, format] of [["Stable_Cascade_B", "Float16"], ["Stable_Cascade_C", "BFloat16"]]) {
    const trial = { format, architecture, sourceSha256: "a".repeat(64), artifactSha256: "b".repeat(64),
      runtime: "ComfyUI 0.48.2", device: "NVIDIA GeForce RTX 3090", tested: 6, identical: 6 };
    function load(stageTrial, changes = {}) {
      const targets = fixture.source.targets.map(t => t.format === format ? { ...t, stageTrial } : t);
      context.sample = { ...fixture, source: { ...fixture.source, kind: "DiffusionModel", architecture, targets, ...changes } };
      run("applyWorkspace(sample)");
    }
    load(trial);
    assert.equal(notes().length, 1);
    assert.equal(notes()[0].dataset.stageTrial, format);
    assert.match(notes()[0].textContent, /All 6 test images matched exactly.*ComfyUI 0\.48\.2.*RTX 3090/);
    assert.equal(data("draft()").target, "Float16");
    picker.value = "forge";
    picker.listeners.change();
    assert.equal(notes().length, 0);
    picker.value = "comfyUi";
    picker.listeners.change();
    assert.equal(notes().length, 1);
    picker.value = "";
    run('state.pins.add("down_blocks."); schedulePlan()');
    assert.equal(notes().length, 0);
    run('state.pins.clear(); schedulePlan(); setMode("budget")');
    assert.equal(notes().length, 0);
    run('setMode("exact")');
    assert.equal(notes().length, 1);
    replies[0]({ data: { eventName: "sourceChanged", data: "Reload the source" } });
    assert.equal(notes().length, 0);
    for (const changes of [{ kind: "Checkpoint" }, { alreadyQuantized: true }, { shards: 2 }, { architecture: "unknown" }]) {
      load(trial, changes);
      assert.equal(notes().length, 0);
    }
    for (const changes of [{ identical: 5 }, { tested: 5, identical: 5 }, { format: "Int8ConvRot" },
                           { artifactSha256: trial.sourceSha256 }, { sourceSha256: "" }]) {
      load({ ...trial, ...changes });
      assert.equal(notes().length, 0);
    }
  }
  run("applyWorkspace(fixture)");
  console.log("PASS Cascade stage guidance follows the measured format and hides stale or inapplicable evidence");
}
checkStageEvidence();

function checkAudioEvidence() {
  const draft = data("draft()"), requests = ports.length;
  const ace = { studyLabel: "ACE-Step 1.5 XL", studySha256: "a".repeat(64), tested: 2, identical: 0,
    withinLimits: 1, worstLatent: 0.35629887, worstSpectrum: 0.31269697, worstWaveform: 0.43528196 };
  const music = { ...ace, studyLabel: "MiniMax Music 3", studySha256: "b".repeat(64), tested: 6,
    withinLimits: 6, worstLatent: 0.13775068, worstSpectrum: 0.15677391, worstWaveform: 0.19733181 };
  const h3 = { ...ace, studyLabel: "MiniMax H3 audio VAE", studySha256: "c".repeat(64), tested: 12,
    withinLimits: 12, worstLatent: 0.007641813, worstSpectrum: 0.004418475,
    worstWaveform: 0.006573851, worstDecoderSpectrum: 0.00090848 };
  function show(target, audio, overrides = {}) {
    context.audioHistory = { id: "audio", request: { destination: "example" },
      report: { target, kind: target === "Float16" ? "Vae" : "DiffusionModel", sourceBytes: 4000,
        outputBytes: 2000, wallSeconds: 1, pendingChecks: [], runtimeVerified: false,
        perceptual: { evaluation: "audio", status: "task-specific-evaluation", tested: 0, identical: 0,
          worst: null, audio, ...overrides } } };
    run("state.history = [audioHistory]; renderHistory()");
    const text = JSON.stringify(elements.get("result-detail").children);
    assert.doesNotMatch(text, /Check saved image scores|LPIPS|passed|recommended|10-second|clips matched/i);
    return text;
  }
  for (const [target, sample, values] of [
    ["Int8ConvRot", ace, /Latent 0\.3563.*Spectrum 0\.3127.*Waveform 0\.4353/],
    ["Int8ConvRot", { ...ace, tested: 8, withinLimits: 6 },
      /Latent 0\.3563.*Spectrum 0\.3127.*Waveform 0\.4353/],
    ["Int8ConvRot", { ...ace, tested: 8, withinLimits: 8, worstLatent: 0.2804376434,
      worstSpectrum: 0.2617802515, worstWaveform: 0.3652178825 },
      /Latent 0\.2804.*Spectrum 0\.2618.*Waveform 0\.3652/],
    ["NvFp4", music, /Latent 0\.1378.*Spectrum 0\.1568.*Waveform 0\.1973/],
    ["Float16", h3, /Latent 0\.007642.*Spectrum 0\.004418.*Decoder-only spectrum 0\.0009085.*Waveform 0\.006574/]
  ]) {
    const text = show(target, sample);
    assert.ok(text.includes(sample.studyLabel) && text.includes(sample.studySha256));
    assert.ok(text.includes(`${sample.withinLimits} of ${sample.tested} audio checks met the error limits`));
    assert.match(text, /0 matched exactly.*Listen to both/i);
    assert.match(text, values);
    if (sample !== h3) assert.doesNotMatch(text, /Decoder-only spectrum/);
  }
  // Earlier ACE reports predate study labels. Never infer a model or duration from the count.
  const older = show("Int8ConvRot", { ...ace, studyLabel: undefined });
  assert.match(older, /1 of 2 audio checks/);
  assert.doesNotMatch(older, /MiniMax|ACE-Step|undefined of/);
  for (const sample of [null, undefined, { ...music, tested: 0 }, { ...music, withinLimits: 7 }, { ...ace, identical: 3 },
    { ...h3, worstDecoderSpectrum: -1 }, { ...music, worstWaveform: null }, { ...ace, studySha256: "" }]) {
    const text = show("NvFp4", sample);
    assert.match(text, /No recorded audio comparison/);
    assert.doesNotMatch(text, /error limits|Audio study SHA-256|Latent|MiniMax|ACE-Step/);
  }
  assert.match(show("Float16", h3, { status: "passed-tested-cases", worst: {} }), /No recorded audio comparison/);
  assert.deepEqual(data("draft()"), draft);
  assert.equal(ports.length, requests);
  run("state.history = []; renderHistory()");
  console.log("PASS audio study counts, exactness, error details and missing evidence preserve Manual settings");
}
checkAudioEvidence();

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
  run(`restoreRequest({ target:"Int4ConvRot", destination:"four-bit", device:"Cpu", depth:"Deep" }, false); renderControls()`);
  assert.equal(elements.get("float-matmul-label").hidden, false, "Manual INT4 supports floating-point activations");
  assert.equal(data("draft()").fullPrecisionMatmul, null);
  assert.match(elements.get("float-matmul-help").textContent, /INT4 weights/);
  run('byId("float-matmul").checked = true; byId("float-matmul").listeners.input()');
  assert.deepEqual(data("draft()").fullPrecisionMatmul, ["*"]);
  run(`restoreRequest({ target:"Int4ConvRot", destination:"some-four-bit", device:"Cpu", depth:"Thorough",
    fullPrecisionMatmul:["a.weight"] }, false); renderControls()`);
  assert.deepEqual(data("draft()").fullPrecisionMatmul, ["a.weight"]);
  assert.match(elements.get("float-matmul-help").textContent, /1 selected projection\b.*INT4 weights/);
  run('selectFormat("Int8ConvRot")');
  assert.equal(data("draft()").fullPrecisionMatmul, null);
  run('byId("float-matmul").checked = true; selectFormat("Int4ConvRot")');
  assert.equal(data("draft()").fullPrecisionMatmul, null);
  run('byId("depth").value = "Fidelity"; renderControls()');
  assert.equal(elements.get("float-matmul-label").hidden, true);
  run(`restoreRequest({ target:"Int8ConvRot", destination:"native-matmul", device:"Cpu",
    depth:"Deep", fullPrecisionMatmul:["*"] }, false); renderControls()`);
  assert.equal(elements.get("float-matmul-label").hidden, false);
  assert.deepEqual(data("draft()").fullPrecisionMatmul, ["*"]);
  run('state.format = "Int8"; byId("depth").value = "Thorough"; renderControls()');
  assert.equal(elements.get("float-matmul-label").hidden, false);
  assert.deepEqual(data("draft()").fullPrecisionMatmul, ["*"]);
  run('state.source = {...state.source, kind:"LanguageModel"}; renderControls()');
  assert.equal(elements.get("float-matmul-label").hidden, true);
  assert.equal(data("draft()").fullPrecisionMatmul, null);
  run('state.source = {...state.source, kind:"DiffusionModel"}');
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
  context.qwen = { ...fixture, source: { ...fixture.source, path: "D:\\models\\qwen.safetensors",
    kind: "DiffusionModel", architecture: "qwen_image", targets: [
      { format: "Int8ConvRot", label: "INT8 ConvRot", available: true, estimatedBytes: 2000000000 }
    ] } };
  const exactMatmul = ["transformer_blocks.0.img_mod.1.weight", "transformer_blocks.0.txt_mod.1.weight"];
  context.exactMatmul = exactMatmul;
  run(`applyWorkspace(qwen); useRecipe({target:"Int8ConvRot", device:"Cpu", depth:"Deep",
    fullPrecisionMatmul:exactMatmul})`);
  assert.deepEqual(data("draft().fullPrecisionMatmul"), exactMatmul);
  assert.match(elements.get("float-matmul-help").textContent, /2 selected projections/);
  run('byId("float-matmul").checked = false; byId("float-matmul").listeners.input()');
  assert.equal(data("draft().fullPrecisionMatmul"), null);
  run('byId("float-matmul").checked = true; byId("float-matmul").listeners.input()');
  assert.deepEqual(data("draft().fullPrecisionMatmul"), ["*"]);
  run("applyWorkspace(fixture); applyWorkspace(qwen)");
  assert.equal(data("draft().fullPrecisionMatmul"), null);
  assert.doesNotMatch(html, /id="qwen-(?:render|prompt|seed|generate)\b/);
  assert.doesNotMatch(script, /rpc\("(?:renderQwen|openQwenRender|revealQwenRender)"/);
  const describe = review => { context.review = review; return run("imageReviewText(review)"); };
  assert.match(describe({ status: "no-matching-evidence", tested: 0 }), /No image comparisons/);
  assert.match(describe({ status: "review-required", tested: 6, identical: 5 }), /review needed.*5 of 6/);
  assert.match(describe({ status: "passed-tested-cases", evaluation: "component", tested: 3, identical: 3 }),
    /Tested cases passed.*3 of 3 component tests/);
  assert.match(describe({ status: "review-required", evaluation: "video-frame", tested: 2, identical: 2 }),
    /Frame review needed.*Motion and audio/);
  assert.match(describe({ evaluation: "language" }), /text and vision/);
  assert.match(describe({ evaluation: "audio" }), /audio comparison/);
  context.historyFixture = { id: "local", request: { destination: "example" },
    report: { kind: "Checkpoint", target: "Float16", sourceBytes: 4000, outputBytes: 2000, wallSeconds: 0.1,
      pendingChecks: [], runtimeVerified: true, perceptual: { status: "review-required", evaluation: "still",
        tested: 2, identical: 1, worst: { lpips: 0.0001, flipP99: 0.12, dreamsim: 0.00003 } } } };
  run("state.history = [historyFixture]; renderHistory()");
  const result = elements.get("result-detail");
  const action = result.children[1].children.find(btn => btn.textContent === "Check saved image scores");
  const response = action.listeners.click({});
  const request = ports.at(-1);
  assert.equal(request.command, "verifyPerceptual");
  assert.deepEqual(JSON.parse(JSON.stringify(request.data)), { id: "local" });
  replies[0]({ data: { id: request.id, result: { status: "passed-tested-cases", evaluation: "still",
    cases: [{ status: "recorded-pixel-identical", scores: { lpips: 0, flipP99: 0, dreamsim: 0 } }] } } });
  await response;
  const resultText = JSON.stringify(result.children);
  assert.match(resultText, /Image review needed/);
  assert.match(resultText, /Tested cases passed/);
  assert.match(resultText, /FLIP P99 0.1200/);
  assert.match(resultText, /Runtime comparison passed/);
  for (const [flags, expected] of [[[true, true], /Every converted weight value matched/],
    [[true, false], /Rounding changed values in 1 of 2/], [[true, undefined], null]]) {
    context.historyFixture.report.weightEvidence = flags.map((castExact, i) => ({
      tensor: "layer" + i, samples: 2, recipe: "test", relativeRmse: 0, baselineRelativeRmse: 0, castExact
    }));
    run("renderHistory()");
    const text = JSON.stringify(result.children);
    assert.match(text, /Sampled relative RMS error/);
    if (expected) assert.match(text, expected);
    else assert.doesNotMatch(text, /Every converted weight value matched|Rounding changed values/);
  }
  assert.equal(data("state.running"), false);
  await checkEmbeddedVae();
  await checkTestedFileSize();
  await checkNvFp4Search();
  console.log("PASS exact case, review, unmeasured and task-specific evidence display");
  console.log("PASS source-specific controls, composed intent, invalid action atomicity, undo, shared evidence, and resume binding");
  console.log("PASS Manual format selection, GPU workload restore, and separate size and GPU limits");
  console.log("PASS native video and isolated Qwen performance display");
  console.log("PASS selective Qwen recipe restore and explicit all-projection override");
  console.log("PASS Qwen Workbench exposes conversion controls without the image render panel");
  console.log("Control-level replay for exact format, budget, quick search, and one selected pin: one goal submission plus selection; the separate-control sequence requires four setting changes.");
}

async function checkNvFp4Search() {
  const depth = elements.get("depth"), device = elements.get("device"), convert = elements.get("run");
  const summary = elements.get("plan-summary"), help = elements.get("nvfp4-help");
  const option = method => depth.querySelector(`[value="Nv${method}"]`);
  const choose = (el, value) => { el.value = value; el.listeners.input(); };
  for (const method of ["Mse", "Balance"]) assert.ok(html.includes(`<option value="Nv${method}"`));
  let timer;
  context.setTimeout = action => (timer = action);
  context.clearTimeout = () => { timer = null; };
  const preview = () => {
    const response = timer();
    const request = ports.at(-1);
    assert.equal(request.command, "plan");
    return async (nvFp4Search, changes) => {
      replies[0]({ data: { id: request.id, result: { outputBytes: 1427436610, availableBytes: 8e9,
        target: { format: "NvFp4", label: "NVFP4", convertedTensors: 148 }, depth: "Quick",
        nvFp4Search, preservedTensors: 226, limitations: [], ...changes } } });
      await response;
    };
  };
  const target = { format: "NvFp4", label: "NVFP4", available: true, estimatedBytes: 1427436610 };
  const source = { ...fixture.source, kind: "DiffusionModel", path: "D:/models/music.safetensors",
    alreadyQuantized: false, targets: [target, ...fixture.source.targets] };
  context.music = { ...fixture, source };
  run("applyWorkspace(music)");
  assert.equal(depth.value, "Deep");
  assert.equal(option("Mse").hidden, false);
  assert.equal(option("Balance").disabled, false);
  assert.equal("nvFp4Search" in data("draft()"), false);
  assert.match(help.textContent, /experimental/i);
  choose(depth, "NvMse");
  const saved = data("draft()");
  assert.equal(saved.nvFp4Search, "Mse");
  assert.equal(saved.depth, "Quick");
  assert.equal(saved.target, "NvFp4");
  const late = preview();
  choose(depth, "NvBalance");
  assert.equal(data("draft()").nvFp4Search, "Balance");
  await preview()("Balance");
  await late("Mse");
  assert.equal(convert.disabled, false);
  assert.match(summary.textContent, /balance/i);
  for (const [mode, changes] of [[undefined], ["Standard"], ["Mse"], ["Balance", { depth: "Deep" }],
    ["Balance", { target: { format: "MxFp8", convertedTensors: 148 } }], ["Balance", { gpuFit: {} }],
    ["Balance", { outputBytes: 0 }], ["Balance", { target: { format: "NvFp4", convertedTensors: 0 } }]]) {
    run("schedulePlan()");
    await preview()(mode, changes);
    assert.equal(convert.disabled, true);
    assert.match(summary.textContent, /NVFP4/);
  }
  choose(device, "Cuda");
  assert.equal(timer, null);
  assert.match(summary.textContent, /CPU/);
  assert.equal(convert.disabled, true);
  choose(device, "Cpu");
  await preview()("Balance");
  assert.equal(convert.disabled, false);
  // A changed method without an input event must not reuse a previously confirmed plan.
  const before = ports.length;
  depth.value = "NvMse";
  await run("run()");
  assert.equal(ports.length, before);
  assert.equal(convert.disabled, true);
  await preview()("Mse");
  const started = run("run()");
  const submitted = ports.at(-1);
  assert.equal(submitted.command, "run");
  assert.equal(submitted.data.nvFp4Search, "Mse");
  assert.equal(submitted.data.depth, "Quick");
  replies[0]({ data: { id: submitted.id, error: "Paused for test" } });
  await started;
  choose(depth, "NvBalance");
  assert.equal(timer, null);
  assert.match(summary.textContent, /NVFP4.*resume/);
  context.savedMusic = saved;
  context.pausedMusic = { ...context.music, pending: { ...saved, source: source.path, destination: "D:/exports/resume" } };
  run("applyWorkspace(fixture); applyWorkspace(pausedMusic)");
  assert.equal(depth.value, "NvMse");
  assert.equal(convert.textContent, "Resume");
  await preview()("Mse");
  assert.equal(convert.disabled, false);
  run('selectFormat("Float16")');
  assert.equal(option("Mse").hidden, true);
  assert.equal(help.hidden, true);
  assert.equal("nvFp4Search" in data("draft()"), false);
  run("useRecipe(savedMusic)");
  assert.equal(depth.value, "NvMse");
  assert.deepEqual(data("draft()"), saved);
  run('state.recipes = [{ name: "Music", version: 1, draft: savedMusic }]; renderRecipes()');
  assert.match(JSON.stringify(elements.get("recipe-library").children), /Block search \(experimental\)/);
  for (const invalid of [{ depth: "Deep" }, { target: "MxFp8" }, { device: "Vulkan" }, { gpuFit: {} },
    { nvFp4Search: "unknown" }, { preferTestedComfyUi: true }, { requantize: true }]) {
    context.invalidMusic = { ...saved, ...invalid };
    assert.throws(() => run("useRecipe(invalidMusic)"), /NVFP4/);
    assert.deepEqual(data("draft()"), saved);
  }
  for (const mode of ["budget", "fit"]) {
    run(`useRecipe(savedMusic); setMode("${mode}")`);
    assert.equal(option("Balance").hidden, true);
    assert.equal("nvFp4Search" in data("draft()"), false);
  }
  run("useRecipe(savedMusic)");
  replies[0]({ data: { eventName: "sourceChanged", data: "Reload" } });
  assert.equal(convert.disabled, true);
  assert.equal(help.hidden, true);
  assert.equal("nvFp4Search" in data("draft()"), false);
  for (const change of [{ alreadyQuantized: true }, { kind: "LanguageModel" }, { container: "Gguf" }]) {
    context.wrongSource = { ...context.music, source: { ...source, ...change } };
    run("applyWorkspace(fixture); applyWorkspace(wrongSource)");
    assert.equal(option("Mse").hidden, true);
    assert.throws(() => run("useRecipe(savedMusic)"), /NVFP4/);
  }
  run('applyWorkspace(fixture); applyWorkspace(music); byId("depth").value = "Quick"; schedulePlan()');
  await preview()("Mse");
  assert.equal(convert.disabled, true);
  run("schedulePlan()");
  await preview()("Standard");
  assert.equal(convert.disabled, false);
  run(`state.history = [{ ...historyFixture, report: { ...historyFixture.report, kind: "DiffusionModel",
    target: "NvFp4", nvFp4Search: "Balance", usedTestedRecipe: false, runtimeVerified: false } }]; renderHistory()`);
  assert.match(JSON.stringify(elements.get("result-detail").children), /NVFP4.*balance/i);
  console.log("PASS manual NVFP4 block methods, stale plans, receipt display, recipe and paused-job identity");
}

async function checkTestedFileSize() {
  const picker = elements.get("destination-app");
  const note = elements.get("plan-tested-recipe");
  const convert = elements.get("run");
  const change = value => { picker.value = value; picker.listeners.change(); };
  let timer;
  context.setTimeout = action => (timer = action);
  context.clearTimeout = () => { timer = null; };
  const preview = () => {
    assert.equal(typeof timer, "function");
    const completion = timer();
    const request = ports.at(-1);
    assert.equal(request.command, "plan");
    return { payload: request.data, async finish(result) {
      replies[0]({ data: { id: request.id, result } });
      await completion;
    } };
  };
  const plain = { target: { label: "FP16", format: "Float16" }, outputBytes: 5000, availableBytes: 9000,
    preservedTensors: 1, limitations: [], candidates: [] };
  const trial = { format: "Float16", bFloat16Vae: true, adaptiveVae: false,
    sourceSha256: "a".repeat(64), artifactSha256: "b".repeat(64), tested: 30,
    runtime: "ComfyUI 0.48.2", device: "RTX 3090" };
  const matched = { ...plain, testedRecipe: trial, bFloat16Vae: true };
  const unrequested = () => assert.equal("preferTestedComfyUi" in data("draft()"), false);
  const source = { ...fixture.source, kind: "Checkpoint", path: "D:/models/size.safetensors",
    appCompatibility: { comfyUi: { name: "ComfyUI", formats: { Float16: { status: "supported" } } },
      forge: { name: "Forge", formats: {} } } };
  context.sized = { ...fixture, source };
  picker.options = [new Element(), ...["comfyUi", "forge"].map(value => ({ value, parentElement: {} }))];
  run('applyWorkspace(sized); byId("depth").value = "Quick"; setMode("budget")');
  change("");
  unrequested();
  change("comfyUi");
  const slow = preview();
  assert.equal(slow.payload.preferTestedComfyUi, true);
  change("forge");
  assert.equal(convert.disabled, true);
  const current = preview();
  assert.equal("preferTestedComfyUi" in current.payload, false);
  await current.finish(plain);
  await slow.finish(matched);
  assert.equal(note.hidden, true);
  assert.equal(data("state.plan").testedRecipe, undefined);
  assert.equal(convert.disabled, false);

  change("comfyUi");
  await preview().finish(matched);
  assert.equal(convert.disabled, false);
  assert.equal(note.hidden, false);
  assert.match(note.textContent, /Earlier tests of FP16 with a BF16 VAE.*30 reference images.*ComfyUI.*3090.*may give different/);
  assert.equal(elements.get("candidate-scores").hidden, true);
  assert.equal(elements.get("plan-compatibility").dataset.compatibility, "conditional");
  const saved = data("draft()");
  assert.equal(saved.preferTestedComfyUi, true);
  for (const property of ["bFloat16Vae", "adaptiveVae", "testedRecipe", "artifactSha256"])
    assert.equal(property in saved, false);
  run('state.pins.add("text."); schedulePlan()');
  unrequested();
  assert.equal(note.hidden, true);
  assert.equal(note.textContent, "");
  run('state.pins.clear(); byId("depth").value = "Fidelity"; schedulePlan()');
  unrequested();
  run('byId("depth").value = "Thorough"; setBudget(0); schedulePlan()');
  unrequested();
  assert.equal(timer, null);
  run('setBudget(1); setMode("fit")');
  unrequested();
  run('selectFormat("Float16"); state.exactLimit = true');
  unrequested();
  await preview().finish(matched);
  assert.equal(convert.disabled, true);
  run('setMode("budget")');
  for (const update of [{ kind: "LanguageModel" }, { kind: "LoRA" }, { alreadyQuantized: true },
                         { shards: 2 }, { container: "Gguf" }]) {
    context.otherSource = { ...source, ...update };
    run("state.source = otherSource");
    unrequested();
  }
  run('state.source = sized.source; byId("depth").value = "Deep"; schedulePlan()');
  const fallback = preview();
  assert.equal(fallback.payload.preferTestedComfyUi, true);
  await fallback.finish({ ...plain, candidates: [{ format: "Float16", outputBytes: 5000,
    relativeRmse: 0.01, sharedTensors: 4 }] });
  assert.equal(convert.disabled, false);
  assert.match(note.textContent, /No tested ComfyUI recipe.*weight errors/);
  assert.equal(elements.get("candidate-scores").hidden, false);
  for (const change of [{ bFloat16Vae: false }, { testedRecipe: null }, { outputBytes: 2 ** 32 },
                         { testedRecipe: { ...trial, artifactSha256: trial.sourceSha256 } },
                         { testedRecipe: { ...trial, format: "BFloat16" } }, { candidates: [{}] }]) {
    run("schedulePlan()");
    await preview().finish({ ...matched, ...change });
    assert.equal(convert.disabled, true);
    assert.equal(note.hidden, true);
  }
  run("schedulePlan()");
  await preview().finish({ ...plain, adaptiveVae: true,
    testedRecipe: { ...trial, bFloat16Vae: false, adaptiveVae: true } });
  assert.equal(convert.disabled, false);
  assert.match(note.textContent, /adaptive VAE rounding/);
  assert.equal("adaptiveVae" in data("draft()"), false);

  change("forge");
  context.savedSize = saved;
  run("useRecipe(savedSize)");
  assert.equal(picker.value, "comfyUi");
  assert.equal(data("draft()").preferTestedComfyUi, true);
  await preview().finish(matched);
  const started = run("run()");
  const submitted = ports.at(-1);
  assert.equal(submitted.command, "run");
  assert.equal(submitted.data.preferTestedComfyUi, true);
  assert.equal("bFloat16Vae" in submitted.data, false);
  assert.equal(picker.disabled, true);
  replies[0]({ data: { id: submitted.id, error: "Paused for test" } });
  await started;
  assert.equal(picker.disabled, false);
  change("forge");
  assert.equal(timer, null);
  assert.match(elements.get("plan-summary").textContent, /Restore the saved ComfyUI/);
  context.savedPause = { ...context.sized, pending: { ...saved, source: source.path, destination: "D:/exports/resume" } };
  run("applyWorkspace(fixture); applyWorkspace(savedPause)");
  assert.equal(picker.value, "comfyUi");
  assert.equal(convert.textContent, "Resume");
  await preview().finish(matched);
  assert.equal(convert.disabled, false);
  replies[0]({ data: { eventName: "sourceChanged", data: "Reload the source" } });
  assert.equal(note.hidden, true);
  assert.equal(convert.disabled, true);
  unrequested();
  run("historyFixture.report.usedTestedRecipe = true; state.history = [historyFixture]; renderHistory()");
  assert.match(JSON.stringify(elements.get("result-detail").children), /previously tested with this file in ComfyUI/);
  console.log("PASS tested ComfyUI File size preference, fallback, stale replies, precision checks, recipes and resume");
}

async function checkEmbeddedVae() {
  const setting = elements.get("preserve-vae-setting");
  const control = elements.get("preserve-vae");
  const help = elements.get("preserve-vae-help");
  const prefix = "first_stage_model.";
  const checkpoint = { ...fixture, source: { ...fixture.source, path: "D:\\models\\full.safetensors",
    kind: "Checkpoint", targets: fixture.source.targets.map(t => ({ ...t, convertedTensors: 3 })),
    tensorCount: 4, tensors: [
      { name: prefix + "decoder.conv_in.weight", dtype: "F32", bytes: 6 * 1024 ** 2 },
      { name: prefix + "encoder.conv_in.weight", dtype: "F32", bytes: 2 * 1024 ** 2 },
      { name: prefix + "decoder.norm.bias", dtype: "F16", bytes: 8192 },
      { name: "model.diffusion_model.conv.weight", dtype: "F32", bytes: 1024 ** 3 }
    ] } };
  context.checkpoint = checkpoint;
  const toggle = checked => { control.checked = checked; control.listeners.change(); };
  const receive = (request, outputBytes) => replies[0]({ data: { id: request.id,
    result: { target: { label: "FP16", format: "Float16" }, outputBytes, preservedTensors: 1,
      availableBytes: 4 * 1024 ** 3, limitations: [] } } });
  let timer;
  context.setTimeout = action => (timer = action);
  context.clearTimeout = () => { timer = null; };
  assert.match(html, /for="preserve-vae"/);
  assert.match(html, /id="preserve-vae" aria-describedby="preserve-vae-help"/);
  for (const change of [
    { kind: "Vae" }, { kind: "DiffusionModel" },
    { tensors: checkpoint.source.tensors.map(t => ({ ...t, dtype: "F16" })) },
    { tensors: [{ name: "first_stage_model_fake.weight", dtype: "F32", bytes: 1024 }] },
    { targets: [{ ...checkpoint.source.targets[0], convertedTensors: 2 }] },
    { targets: checkpoint.source.targets.filter(t => t.format !== "Float16") }
  ]) {
    context.other = { ...checkpoint, source: { ...checkpoint.source, ...change } };
    run('applyWorkspace(other); selectFormat("Float16")');
    toggle(true);
    assert.equal(setting.hidden, true);
    assert.deepEqual(data("draft().preserve"), []);
  }
  run("applyWorkspace({ ...checkpoint, source: { ...checkpoint.source, tensorCount: 32000 } })");
  assert.doesNotMatch(help.textContent, /MiB/);
  run("applyWorkspace(checkpoint)");
  assert.equal(setting.hidden, false);
  assert.equal(control.checked, false);
  assert.match(help.textContent, /4\.0 MiB/);
  run('state.pins.add("first_stage_model.encoder."); renderWorkbench()');
  assert.match(help.textContent, /3\.0 MiB/);
  toggle(true);
  const on = timer();
  const first = ports.at(-1);
  assert.deepEqual([...first.data.preserve], [prefix + "encoder.", prefix]);
  toggle(false);
  const off = timer();
  const second = ports.at(-1);
  assert.deepEqual([...second.data.preserve], [prefix + "encoder."]);
  assert.equal(elements.get("run").disabled, true);
  receive(second, 5000);
  await off;
  receive(first, 9000);
  await on;
  assert.equal(data("state.plan.outputBytes"), 5000);
  toggle(true);
  run('selectFormat("BFloat16")');
  assert.equal(setting.hidden, true);
  assert.deepEqual(data("draft().preserve"), [prefix + "encoder."]);
  run('selectFormat("Float16"); setMode("fit")');
  assert.deepEqual(data("draft().preserve"), [prefix + "encoder."]);
  run('setMode("exact")');
  assert.deepEqual(data("draft().preserve"), [prefix + "encoder.", prefix]);
  const active = timer();
  const stale = ports.at(-1);
  replies[0]({ data: { eventName: "sourceChanged", data: "Reload the source" } });
  receive(stale, 7000);
  await active;
  assert.equal(data("state.plan"), null);
  assert.equal(setting.hidden, true);
  assert.equal(timer, null);
  run("applyWorkspace(checkpoint)");
  assert.equal(control.checked, false);
  assert.deepEqual(data("draft().preserve"), [prefix + "encoder."]);
  run('state.pins.add("first_stage_"); renderWorkbench()');
  assert.equal(control.checked, true);
  assert.equal(control.disabled, true);
  toggle(false);
  assert.deepEqual(data("draft().preserve"), [prefix + "encoder.", "first_stage_"]);
  context.paused = { ...checkpoint, pending: { target: "Float16", source: checkpoint.source.path,
    destination: "D:\\exports\\paused", preserve: [prefix, "model.block."], device: "Cpu", depth: "Quick" } };
  run('applyWorkspace(fixture); applyWorkspace(paused)');
  assert.equal(elements.get("run").textContent, "Resume");
  assert.equal(control.checked, true);
  toggle(false);
  assert.equal(timer, null);
  assert.match(elements.get("plan-summary").textContent, /pins to resume/);
  assert.equal(elements.get("run").disabled, true);
  toggle(true);
  assert.deepEqual(data("draft().preserve").sort(), [prefix, "model.block."]);
  assert.equal(typeof timer, "function");
  run("state.running = true; renderControls()");
  toggle(false);
  assert.equal(control.checked, true);
  run("state.running = false; applyWorkspace(fixture)");
  assert.equal(setting.hidden, true);
  assert.deepEqual(data("draft().preserve"), []);
  console.log("PASS opt-in FP16 VAE protection, overlapping pins, stale replies, source reload and resume binding");
  await checkBf16Vae(checkpoint, toggle, () => timer, receive);
}

async function checkBf16Vae(checkpoint, keepOriginal, currentTimer, receive) {
  const setting = elements.get("bf16-vae-setting");
  const control = elements.get("bf16-vae");
  const original = elements.get("preserve-vae");
  const toggle = checked => { control.checked = checked; control.listeners.change(); };
  assert.match(html, /id="bf16-vae" aria-describedby="bf16-vae-help"/);
  const rounding = elements.get("vae-rounding");
  const choose = value => { rounding.value = value; rounding.listeners.change(); };
  for (const kind of ["Checkpoint", "Vae"]) {
    context.fp32Vae = { ...checkpoint, source: { ...checkpoint.source, kind,
      path: "D:\\models\\" + kind + "-fp32.safetensors",
      tensors: checkpoint.source.tensors.map(t => ({ ...t, dtype: "F32" })) } };
    run('applyWorkspace(fp32Vae); selectFormat("Float16"); renderVae()');
    assert.equal(elements.get("vae-rounding-setting").hidden, false);
    assert.equal(rounding.value, "standard");
    choose("guard");
    assert.equal(data("draft()").guardVaeRounding, true);
    choose("adaptive");
    assert.equal(data("draft()").adaptiveVae, true);
    assert.equal("guardVaeRounding" in data("draft()"), false);
    run('state.pins.add("first_stage_model."); schedulePlan()');
    assert.equal("adaptiveVae" in data("draft()"), false);
    run('state.pins.clear(); schedulePlan()');
    assert.equal(rounding.value, "standard");
  }
  assert.match(html, /Use BF16 for the VAE \(experimental\)/);
  run("applyWorkspace(checkpoint)");
  assert.equal(setting.hidden, true); // This input includes an FP16 VAE bias.
  toggle(true);
  assert.equal("bFloat16Vae" in data("draft()"), false);
  context.hybrid = { ...checkpoint, source: { ...checkpoint.source,
    tensors: checkpoint.source.tensors.map(t => t.dtype === "F16" ? { ...t, dtype: "BF16" } : t) } };
  const picker = elements.get("destination-app");
  const help = () => elements.get("bf16-vae-help").textContent;
  const verified = { architecture: "sdxl", family: "sdxl", format: "Float16", bFloat16Vae: true,
    sourceSha256: "c".repeat(64), artifactSha256: "d".repeat(64), savedVsOriginalVaeBytes: 167307478,
    runtime: "ComfyUI 0.48.2", device: "NVIDIA GeForce RTX 3090", tested: 30, identical: 30 };
  function loadEvidence(changes = {}) {
    const targets = context.hybrid.source.targets.map(t => t.format === "Float16" ?
      { ...t, checkpointTrial: { ...verified, ...changes } } : t);
    context.confirmed = { ...context.hybrid, sourceRevision: 1, source: { ...context.hybrid.source, targets } };
    run("applyWorkspace(confirmed)");
  }
  loadEvidence();
  assert.match(help(), /all 30 test images matched.*ComfyUI 0\.48\.2.*3090.*saved 159\.6 MiB/);
  assert.equal(control.checked, false);
  assert.equal("bFloat16Vae" in data("draft()"), false);
  picker.value = "forge";
  picker.listeners.change();
  assert.doesNotMatch(help(), /30 test/);
  assert.equal(control.disabled, false);
  picker.value = "comfyUi";
  picker.listeners.change();
  assert.match(help(), /30 test/);
  picker.value = "";
  run('state.pins.add("text."); schedulePlan()');
  assert.doesNotMatch(help(), /30 test/);
  run('state.pins.clear(); schedulePlan()');
  assert.match(help(), /30 test/);
  replies[0]({ data: { eventName: "sourceChanged", data: "Reload the source" } });
  assert.doesNotMatch(help(), /30 test/);
  run("applyWorkspace(confirmed)");
  assert.doesNotMatch(help(), /30 test/);
  assert.equal(elements.get("reload-source").hidden, false);
  assert.equal(elements.get("run").disabled, true);
  run("applyWorkspace({ ...confirmed, sourceRevision: 2 })");
  assert.match(help(), /30 test/);
  replies[0]({ data: { eventName: "sourceChanged", sourceRevision: 1, data: "Old file" } });
  assert.match(help(), /30 test/);
  run("applyWorkspace({ ...confirmed, sourceRevision: 2, sourceChanged: true })");
  assert.doesNotMatch(help(), /30 test/);
  run("applyWorkspace(hybrid)");
  for (const bad of [{ identical: 29 }, { tested: 6, identical: 6 }, { bFloat16Vae: false },
    { architecture: "latent_diffusion" }, { savedVsOriginalVaeBytes: 0 }, { artifactSha256: verified.sourceSha256 }]) {
    loadEvidence(bad);
    assert.doesNotMatch(help(), /30 test/);
  }
  console.log("PASS exact checkpoint guidance, manual opt-in, missing or stale evidence and destination changes");
  run("applyWorkspace(hybrid)");
  assert.equal(setting.hidden, false);
  assert.match(elements.get("bf16-vae-help").textContent, /only if your app runs the VAE in BF16/);
  assert.equal(control.checked, false);
  assert.equal("bFloat16Vae" in data("draft()"), false);
  keepOriginal(true);
  assert.equal(control.disabled, true);
  toggle(true);
  assert.deepEqual(data("draft().preserve"), ["first_stage_model."]);
  assert.equal("bFloat16Vae" in data("draft()"), false);
  keepOriginal(false);
  toggle(true);
  assert.equal(original.disabled, true);
  keepOriginal(true);
  assert.equal(control.checked, true);
  assert.deepEqual(data("draft().preserve"), []);
  const pending = currentTimer()();
  const trial = ports.at(-1);
  assert.equal(trial.data.bFloat16Vae, true);
  receive(trial, 9000); // A host that ignores the requested precision must not enable export.
  await pending;
  assert.equal(elements.get("run").disabled, true);
  assert.match(elements.get("plan-summary").textContent, /VAE precision differs/);
  toggle(false);
  assert.equal("bFloat16Vae" in data("draft()"), false);
  toggle(true);
  run('state.pins.add("first_stage_model.encoder."); schedulePlan()');
  assert.equal(control.disabled, true);
  assert.equal(control.checked, false);
  assert.equal("bFloat16Vae" in data("draft()"), false);
  assert.deepEqual(data("draft().preserve"), ["first_stage_model.encoder."]);
  run('state.pins.clear(); state.pins.add("model."); schedulePlan()');
  assert.equal(setting.hidden, true);
  run('state.pins.clear(); schedulePlan()');
  toggle(true);
  run('byId("depth").value = "Fidelity"; byId("depth").listeners.input()');
  assert.equal(setting.hidden, true);
  assert.equal("bFloat16Vae" in data("draft()"), false);
  run('byId("depth").value = "Quick"; schedulePlan()');
  assert.equal(control.checked, false);
  context.hybridRecipe = { target: "Float16", bFloat16Vae: true, preserve: ["text."], depth: "Quick", device: "Cpu" };
  run("useRecipe(hybridRecipe)");
  assert.equal(control.checked, true);
  assert.throws(() => run('useRecipe({...hybridRecipe, preserve:["first_"]})'), /unpinned FP32 VAE/);
  assert.equal(data("draft().bFloat16Vae"), true);
  run('setMode("fit")');
  assert.equal(setting.hidden, true);
  assert.equal("bFloat16Vae" in data("draft()"), false);
  context.pausedHybrid = { ...context.hybrid, pending: { ...context.paused.pending, ...context.hybridRecipe } };
  run("applyWorkspace(fixture); applyWorkspace(pausedHybrid)");
  assert.equal(control.checked, true);
  assert.equal(elements.get("run").textContent, "Resume");
  toggle(false);
  assert.equal(currentTimer(), null);
  assert.match(elements.get("plan-summary").textContent, /VAE setting/);
  run('state.destination = "D:/alternate"; schedulePlan()');
  assert.equal(elements.get("run").textContent, "Convert");
  assert.equal(typeof currentTimer(), "function");
  run('state.destination = "d:/EXPORTS/"; schedulePlan()');
  assert.equal(elements.get("run").textContent, "Resume");
  assert.equal(currentTimer(), null);
  assert.match(elements.get("plan-summary").textContent, /VAE setting/);
  elements.get("destination-app").value = "app";
  run('state.source.appCompatibility = { app: { name: "Example", formats: { Float16: { status: "supported" } } } }; renderOptions()');
  const fp16Detail = () => elements.get("options").children.find(row => row.dataset.format === "Float16")
    .children[0].children[0];
  assert.equal(fp16Detail().dataset.compatibility, "supported");
  toggle(true);
  assert.equal(fp16Detail().dataset.compatibility, "conditional");
  assert.match(elements.get("destination-app-summary").textContent, /No documented direct match/);
  const resumed = currentTimer()();
  const request = ports.at(-1);
  assert.equal(request.data.bFloat16Vae, true);
  assert.deepEqual([...request.data.preserve], ["text."]);
  replies[0]({ data: { id: request.id, result: { bFloat16Vae: true, target: { label: "FP16", format: "Float16" },
    outputBytes: 9000, preservedTensors: 1, availableBytes: 50000, limitations: [] } } });
  await resumed;
  assert.equal(elements.get("run").disabled, false);
  const guidance = elements.get("plan-compatibility");
  assert.equal(guidance.dataset.compatibility, "conditional");
  assert.match(guidance.textContent, /mixed FP16 and BF16 weights/);
  assert.doesNotMatch(guidance.textContent, /Documented match/);
  for (const status of ["unsupported", "unknown"]) {
    context.status = status;
    run("state.source.appCompatibility.app.formats.Float16.status = status; renderOptions(); renderPlanCompatibility()");
    assert.equal(fp16Detail().dataset.compatibility, status);
    assert.equal(guidance.dataset.compatibility, status);
  }
  run('state.source.appCompatibility.app.formats.Float16.status = "supported"');
  toggle(false);
  assert.equal(fp16Detail().dataset.compatibility, "supported");
  elements.get("destination-app").value = "";
  run('delete state.source.appCompatibility; state.destination = "D:/alternate"; schedulePlan()');
  const newPlan = currentTimer()();
  receive(ports.at(-1), 9000);
  await newPlan;
  const started = run("run()");
  const submitted = ports.at(-1);
  assert.equal(submitted.command, "run");
  assert.equal("bFloat16Vae" in submitted.data, false);
  replies[0]({ data: { id: submitted.id, error: "Paused for test" } });
  await started;
  replies[0]({ data: { eventName: "sourceChanged", data: "Reload the source" } });
  assert.equal(setting.hidden, true);
  assert.equal("bFloat16Vae" in data("draft()"), false);
  console.log("PASS experimental BF16 VAE opt-in, host confirmation, pin conflicts, recipe safety and resume");
  console.log("PASS mixed VAE app guidance and full-path resume with the same folder name in two destinations");
}
