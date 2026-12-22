"use strict";

const bridge = window.chrome?.webview;
const byId = id => document.getElementById(id);
const pending = new Map();
const gib = 1024 ** 3;
const vaePrefix = "first_stage_model.";
let nextMessage = 0;
let planRevision = 0;
let planTimer;
let activeId;
let selectedTensor;
let intentUndo;
let onlineListing;
const state = {
  source: null, destination: null, recipes: [], history: [], pendingJob: null,
  suggestion: null, mode: "exact", format: null, exactLimit: false, pins: new Set(), plan: null, running: false,
  vaeTensors: [], keepVae: false, bFloat16Vae: false, vaeRounding: "standard", roundQ8FallbackToFp16: false,
  roundFp8FallbackToFp16: false, exactBf16: false, audioDetail: false, audioLocks: []
};
const compatibilityLabels = {
  supported: { label: "Documented match", order: 0 },
  conditional: { label: "Check requirements", order: 1 },
  unknown: { label: "Compatibility unknown", order: 2 },
  unsupported: { label: "Unsupported by this app", order: 3 }
};

function rpc(command, data = {}) {
  if (!bridge) return Promise.reject(new Error("Open the Windows app to work with local model files."));
  const id = ++nextMessage;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    bridge.postMessage({ id, command, data });
  });
}
bridge?.addEventListener("message", ({ data }) => {
  if (data.id) {
    const handler = pending.get(data.id);
    pending.delete(data.id);
    if (data.error) handler?.reject(new Error(data.error));
    else handler?.resolve(data.result);
  } else if (data.eventName === "workspace") {
    applyWorkspace(data.data);
  } else if (data.eventName === "notice") {
    notice(data.data);
  } else if (data.eventName === "progress") {
    renderProgress(data.data);
  } else if (data.eventName === "tinyProgress") {
    if (tiny.busy && !byId("tiny-cancel").disabled) tinyProgress(data.data);
  } else if (data.eventName === "showResults") {
    view("results");
  } else if (data.eventName === "sourceChanged") {
    if (data.sourceRevision != null && data.sourceRevision !== state.sourceRevision) return;
    state.sourceChanged = true;
    state.audioDetail = false;
    state.audioLocks = [];
    state.exactBf16 = false;
    state.roundQ8FallbackToFp16 = false;
    state.roundFp8FallbackToFp16 = false;
    if (selectedNvFp4Search()) byId("depth").value = "Deep";
    renderSourceWarnings();
    state.keepVae = false;
    state.bFloat16Vae = false;
    state.vaeRounding = "standard";
    intentUndo = null;
    byId("undo-intent").hidden = true;
    byId("reload-source").hidden = false;
    byId("source-comfy-load").hidden = true;
    byId("source-online").hidden = true;
    notice(data.data);
    schedulePlan();
  }
});

function tag(name, text = "", cls = "") {
  const element = document.createElement(name);
  if (text !== "") element.textContent = text;
  if (cls) element.className = cls;
  return element;
}
function button(text, fn, cls = "button quiet") {
  const el = tag("button", text, cls);
  el.type = "button";
  el.addEventListener("click", async () => {
    try { await fn(); } catch (err) { notice(err.message); }
  });
  return el;
}
function set(id, value = "") { byId(id).textContent = value; }
function pathName(path) { return path?.split(/[\\/]/).filter(Boolean).at(-1) ?? ""; }
function windowsPathKey(path) { return path.replaceAll("/", "\\").replace(/\\+$/, "").toLowerCase(); }
function exportPath(name) { return state.destination.replace(/[\\/]+$/, "") + "\\" + name; }
function isPendingExport(name) {
  const job = state.pendingJob;
  return !!(name && state.destination && state.source?.path && job?.source && job.destination &&
    windowsPathKey(job.source) === windowsPathKey(state.source.path) &&
    windowsPathKey(job.destination) === windowsPathKey(exportPath(name)));
}
function stem(path) { return pathName(path).replace(/\.safetensors\.index\.json$|\.safetensors$|\.gguf$|\.ckpt$/i, ""); }
function formatBytes(n) {
  if (!Number.isFinite(n)) return "—";
  if (n >= gib) return (n / gib).toFixed(n < gib * 10 ? 2 : 1) + " GiB";
  if (n >= 1024 ** 2) return (n / 1024 ** 2).toFixed(1) + " MiB";
  if (n >= 1024) return (n / 1024).toFixed(1) + " KiB";
  return n.toLocaleString() + " B";
}
function duration(seconds) {
  return seconds >= 60 ? (seconds / 60).toFixed(1) + " min" : seconds.toFixed(1) + " s";
}
function notice(text) {
  set("notice-text", text);
  byId("notice").hidden = !text;
}
function renderSourceWarnings() {
  const warnings = state.sourceChanged ? null : state.source?.warnings;
  const text = Array.isArray(warnings) ? warnings.filter(w => typeof w === "string" && w.trim()).join("\n") : "";
  const display = byId("source-warnings");
  display.hidden = !text;
  if (display.textContent !== text) display.textContent = text;
}
function view(id) {
  for (const el of document.querySelectorAll(".view")) el.hidden = el.id !== id;
  for (const el of document.querySelectorAll(".nav")) {
    const selected = el.dataset.view === id;
    el.classList.toggle("selected", selected);
    el.setAttribute("aria-pressed", String(selected));
  }
  if (id === "integration") loadWindowsInfo().catch(err => notice(err.message));
}
function defaultName() {
  const variant = state.mode === "fit" ? "gpu-fit" : state.mode === "budget" ? "size-limit" : String(state.format ?? "export").toLowerCase();
  return (stem(state.source?.path).slice(0, 76) + "-" + variant).replace(/[<>:"/\\|?*]/g, "_");
}
function formatName(value) {
  return state.source?.targets.find(t => t.format === value)?.label ??
    ({ Float16: "FP16", BFloat16: "BF16", ScaledFp8: "Scaled FP8", Int8ConvRot: "INT8 ConvRot", Auto: "Size limit" })[value] ?? value;
}
function applyWorkspace(snapshot) {
  if (snapshot.sourceRevision != null && snapshot.sourceRevision < state.sourceRevision) return;
  const sameInspection = snapshot.sourceRevision != null && snapshot.sourceRevision === state.sourceRevision;
  const stale = snapshot.sourceChanged === true || (sameInspection && state.sourceChanged === true);
  const changed = state.source?.path !== snapshot.source?.path;
  state.sourceRevision = snapshot.sourceRevision;
  state.source = snapshot.source;
  state.vaeTensors = embeddedVae(state.source);
  state.audioLocks = stale ? [] : audioDetailLocks(state.source);
  if (changed || stale || (snapshot.sourceRevision != null && !sameInspection)) {
    state.audioDetail = false;
    state.roundQ8FallbackToFp16 = false;
    state.roundFp8FallbackToFp16 = false;
    state.exactBf16 = false;
    if (selectedNvFp4Search()) byId("depth").value = "Deep";
    intentUndo = null;
  }
  if (changed || stale) state.vaeRounding = "standard";
  if (changed || !state.vaeTensors.length) {
    state.keepVae = false;
    state.bFloat16Vae = false;
  }
  state.onlineMatch = stale ? null : snapshot.onlineMatch;
  state.sourceChanged = stale;
  byId("reload-source").hidden = !stale;
  state.destination = snapshot.destination;
  state.history = snapshot.history ?? [];
  state.recipes = snapshot.recipes ?? [];
  state.pendingJob = snapshot.pending;
  state.pendingDownload = snapshot.pendingDownload;
  state.runtimeEvaluationAvailable = snapshot.runtimeEvaluationAvailable;
  state.comfyCoverageAvailable = snapshot.comfyCoverageAvailable;
  set("comfy-profile-status", state.comfyCoverageAvailable ? "Local runtime profile connected." :
    "Connect a trusted local runtime profile to check loads and run supported GPU benchmarks.");
  state.suggestion = snapshot.suggestion;
  if (changed && state.source) {
    const available = state.source.targets.filter(t => t.available);
    state.mode = "exact";
    state.exactLimit = false;
    state.format = available.find(t => t.format === "Int8ConvRot")?.format ?? available[0]?.format ?? null;
    state.pins = new Set();
    state.floatMatmulWeights = null;
    state.languageCalibration = null;
    selectedTensor = null;
    byId("source-comfy-load").hidden = true;
    byId("requantize").checked = false;
    byId("float-matmul").checked = false;
    byId("device").value = "Auto";
    byId("depth").value = "Deep";
    byId("cpu-threads").value = "";
    byId("gpu-devices").value = "";
    const total = Math.max(0.000001, state.source.sourceBytes / gib);
    byId("budget").min = String(total / 1000);
    byId("budget").max = String(total);
    byId("budget").step = String(total / 1000);
    byId("budget-value").value = String(+(total * 0.62).toPrecision(5));
    byId("budget").value = byId("budget-value").value;
    byId("export-name").value = defaultName();
  }
  try {
    if (!stale && !sameInspection && snapshot.branch) restoreRequest(snapshot.branch, true);
    else if (!stale && changed && isPendingExport(pathName(snapshot.pending?.destination))) restoreRequest(snapshot.pending, false);
  } catch (err) { notice(err.message); }
  renderWorkbench();
  renderSourceWarnings();
  renderHistory();
  renderRecipes();
  schedulePlan();
}
const samplingControls = { steps: "fit-steps", guidance: "fit-guidance", sampler: "fit-sampler",
  scheduler: "fit-scheduler", auraFlowShift: "fit-aura-shift", negativePrompt: "fit-negative" };

function fillSampling(sampling, name = "") {
  state.fitSamplingExplicit = !!sampling;
  for (const [key, id] of Object.entries(samplingControls)) byId(id).value = sampling?.[key] ?? "";
  byId("fit-sampling").open = !!sampling;
  set("fit-workflow-name", name);
  byId("fit-workflow-name").hidden = !name;
}

function samplingDraft() {
  const sampling = {};
  for (const [key, id] of Object.entries(samplingControls)) {
    const raw = String(byId(id).value ?? "");
    if (raw === "") continue;
    sampling[key] = ["steps", "guidance", "auraFlowShift"].includes(key) ? Number(raw) : raw;
  }
  return Object.keys(sampling).length || state.fitSamplingExplicit ? { sampling } : {};
}

function restoreRequest(request, branch) {
  checkFp8Recipe(request);
  state.mode = request.gpuFit ? "fit" : request.target === "Auto" ? "budget" : "exact";
  if (request.preferTestedComfyUi === true && state.mode === "budget" && state.source?.kind !== "LanguageModel") {
    // A resumed job may arrive before the first render has populated this picker.
    renderDestinationApps(state.source?.appCompatibility);
    byId("destination-app").value = "comfyUi";
  }
  state.format = request.target;
  state.exactLimit = state.mode === "exact" && Number.isFinite(request.maximumBytes);
  state.pins = new Set(request.preserve ?? []);
  state.keepVae = offersVae() && state.pins.delete(vaePrefix);
  state.bFloat16Vae = request.bFloat16Vae === true;
  state.roundQ8FallbackToFp16 = request.roundQ8FallbackToFp16 === true;
  state.roundFp8FallbackToFp16 = request.roundFp8FallbackToFp16 === true;
  state.exactBf16 = request.exactBf16 === true;
  state.vaeRounding = vaeMode(request);
  state.languageCalibration = request.languageCalibration ?? null;
  byId("device").value = request.device;
  byId("depth").value = nvFp4Label(request.nvFp4Search) ? "Nv" + request.nvFp4Search : request.depth;
  const matmul = request.fullPrecisionMatmul;
  state.floatMatmulWeights = matmul?.length && !matmul.includes("*") ? [...matmul] : null;
  byId("float-matmul").checked = Boolean(matmul?.length);
  byId("cpu-threads").value = request.resources?.cpuThreads ?? "";
  byId("gpu-devices").value = request.resources?.gpuDevices ?? "";
  byId("requantize").checked = request.allowRequantization;
  // A saved conversion carries the effective precision locks. Fold only a complete
  // detail set back into one control, leaving all additional pins editable.
  state.audioDetail = offersAudioDetail() && !audioConflict(true) && state.audioLocks.every(name => state.pins.has(name));
  if (state.audioDetail) for (const name of state.audioLocks) state.pins.delete(name);
  if (request.maximumBytes) {
    byId("budget-value").value = request.maximumBytes / gib;
    byId("budget").value = byId("budget-value").value;
  }
  if (request.gpuFit) {
    byId("vram-budget").value = request.gpuFit.maximumVramBytes / gib;
    byId("workload-width").value = request.gpuFit.width;
    byId("workload-height").value = request.gpuFit.height;
    byId("low-disk-fit").checked = request.gpuFit.lowDisk ?? true;
  }
  state.fitTrialRecipes = request.gpuFit?.trialRecipes ?? null;
  fillSampling(request.gpuFit?.sampling);
  byId("export-name").value = pathName(request.destination) + (branch ? "-branch" : "");
}
function renderWorkbench() {
  byId("resume-download").hidden = !state.pendingDownload;
  byId("merge-shards").hidden = (state.source?.shards ?? 0) < 2;
  const language = state.source?.kind === "LanguageModel";
  byId("probe-comfy").hidden = language || !state.comfyCoverageAvailable || state.source?.container !== "Safetensors";
  if (byId("comfy-match").dataset.path !== state.source?.path) byId("comfy-match").hidden = true;
  const s = state.source;
  byId("empty").hidden = !!s;
  byId("loaded").hidden = !s;
  if (!s) return;
  byId("verify-source-comfy").hidden = !state.comfyCoverageAvailable || s.shards !== 1 ||
    s.container !== "Safetensors" || !["Checkpoint", "DiffusionModel"].includes(s.kind);
  const match = state.onlineMatch;
  byId("source-online").hidden = !match;
  set("source-online", match ? `Online source receipt for ${match.provider} revision ${match.revision.slice(0, 12)}` : "");
  set("source-name", pathName(s.path));
  byId("source-name").title = s.path;
  let identity = ({ DiffusionModel: "Diffusion model", Checkpoint: "Checkpoint", LoRA: "LoRA", Vae: "VAE",
    TextEncoder: "Text encoder", VisionEncoder: "Vision encoder", ControlNet: "ControlNet", Upscaler: "Upscaler",
    LanguageModel: "Language model" })[s.kind] ?? "Unknown artifact";
  if (s.architecture !== "unknown") identity += " · " + s.architecture.replaceAll("_", " ");
  identity += " · " + (s.container === "Gguf" ? "GGUF" : "Safetensors");
  if (s.alreadyQuantized) identity += " · Quantized source";
  set("source-kind", identity);
  set("source-size", formatBytes(s.sourceBytes));
  set("source-tensors", s.tensorCount.toLocaleString());
  set("source-shards", s.shards);
  byId("suggestion").hidden = !state.suggestion;
  if (state.suggestion) {
    set("suggestion-text", formatName(state.suggestion.target) + " used on " + state.suggestion.count + " matching exports");
  }
  set("parent-path", state.destination ?? "Choose a destination");
  byId("parent-path").title = state.destination ?? "";
  byId("exact-mode").setAttribute("aria-pressed", state.mode === "exact");
  byId("budget-mode").setAttribute("aria-pressed", state.mode === "budget");
  byId("gpu-fit-mode").setAttribute("aria-pressed", state.mode === "fit");
  byId("gpu-fit-mode").hidden = language;
  const quantizedLanguage = language && (state.mode === "budget" ||
    !["Float16", "BFloat16", "GgufF16", "GgufBF16"].includes(state.format));
  const packedGguf = quantizedLanguage && (state.mode === "budget" ||
    state.source.targets.find(t => t.format === state.format)?.runtime === "llama.cpp language GGUF");
  const calibratedInt4 = language && state.mode === "exact" &&
    ["GptqInt4", "AwqInt4", "AutoRoundInt4"].includes(state.format);
  const exl = language && state.mode === "exact" && ["Exl2", "Exl3"].includes(state.format);
  const cpuOnly = language && !exl && (state.mode === "budget" || !["Float16", "BFloat16"].includes(state.format));
  byId("preserve-precision").hidden = language;
  byId("gpu-limit-setting").hidden = cpuOnly || exl && state.format === "Exl2";
  for (const [value, unavailable] of [["Cpu", exl], ["Cuda", cpuOnly], ["Vulkan", cpuOnly || exl]]) {
    const option = byId("device").querySelector(`[value="${value}"]`);
    option.hidden = option.disabled = unavailable;
  }
  if (byId("device").selectedOptions[0]?.disabled) byId("device").value = "Auto";
  const depths = byId("depth");
  for (const [value, imageLabel, languageLabel] of [
    ["Deep", "Weight comparison", "Standard preset"],
    ["Thorough", "Adaptive weight tuning", "Importance calibration"],
    ["Fidelity", "Runtime fidelity", "Compare on held-out text"],
    ["Quick", "Direct conversion", "Direct conversion"]
  ]) {
    const option = depths.querySelector(`[value="${value}"]`);
    option.textContent = exl && value === "Thorough" ? "Deeper calibration" : exl && value === "Quick" ? "Short calibration" :
      state.format === "Exl2" && value === "Deep" ? "Fidelity tuning" :
      calibratedInt4 && value === "Thorough" ? "More calibration iterations" : language ? languageLabel : imageLabel;
    option.hidden = option.disabled = language && (value === "Quick" && !exl || value === "Fidelity" && !packedGguf ||
      value === "Thorough" && !packedGguf && !calibratedInt4 && !exl);
  }
  if (selectedNvFp4Search() ? !offersNvFp4Search() : depths.selectedOptions[0]?.disabled) depths.value = "Deep";
  byId("language-calibration").hidden = !packedGguf && !calibratedInt4;
  byId("clear-language-calibration").hidden = !state.languageCalibration;
  set("language-calibration-name", state.languageCalibration ? pathName(state.languageCalibration) : "Included calibration text");
  byId("budget-controls").hidden = state.mode !== "budget" && !state.exactLimit;
  byId("fit-controls").hidden = state.mode !== "fit";
  byId("format-controls").hidden = state.mode === "fit";
  byId("destination-app-settings").hidden = language;
  renderDestinationApps(s.appCompatibility);
  byId("depth-setting").hidden = state.mode === "fit";
  byId("undo-intent").hidden = !intentUndo;
  set("target-label", state.mode === "fit" ? "Fastest measured recipe" :
    state.mode === "budget" ? "Automatic selection" : formatName(state.format) ?? "");
  renderOptions();
  renderPins();
  renderControls();
}
function renderDestinationApps(profiles) {
  if (!profiles) return;
  const picker = byId("destination-app");
  const entries = Object.entries(profiles);
  if (picker.options.length === entries.length + 1 &&
      Array.from(picker.options).slice(1).every(option =>
        profiles[option.value]?.group === option.parentElement.label)) return;

  const selection = picker.value;
  const groups = new Map();
  for (const [id, profile] of entries) {
    if (!groups.has(profile.group)) {
      const group = tag("optgroup");
      group.label = profile.group;
      groups.set(profile.group, group);
    }
    const option = tag("option", profile.name);
    option.value = id;
    groups.get(profile.group).append(option);
  }
  picker.replaceChildren(picker.options[0], ...groups.values());
  picker.value = Object.hasOwn(profiles, selection) ? selection : "";
}
function selectedDestinationApp() {
  const picker = byId("destination-app");
  if (!state.source || state.source.kind === "LanguageModel" || state.mode === "fit" || !picker.value) return null;
  const profile = state.source.appCompatibility?.[picker.value];
  return { name: profile?.name ?? picker.selectedOptions[0].textContent, formats: profile?.formats };
}
function assessFormat(app, format, bf16Vae = false) {
  const entry = app.formats?.[format];
  const status = Object.hasOwn(compatibilityLabels, entry?.status) ? entry.status : "unknown";
  if (bf16Vae && format === "Float16" && (status === "supported" || status === "conditional")) {
    const other = status === "conditional" && entry.reason ? entry.reason + " " : "";
    return { status: "conditional", ...compatibilityLabels.conditional,
      reason: other + "Check that this app loads mixed FP16 and BF16 weights and runs the VAE in BF16." };
  }
  return { status, ...compatibilityLabels[status], reason: entry?.reason };
}
function manualVaeEvidence() {
  const source = state.source;
  const trial = source?.vaePrecisionEvidence;
  if (trial?.format === "BFloat16" && state.exactBf16) return null;
  if (trial?.format === "Float16" && state.vaeRounding !== "standard") return null;
  return source?.kind === "Vae" && validPrecisionTrial(trial) ? trial : null;
}
function manualStageEvidence() {
  const source = state.source;
  if (source?.kind !== "DiffusionModel" || source.alreadyQuantized) return null;
  const format = source.architecture === "Stable_Cascade_B" ? "Float16" :
    source.architecture === "Stable_Cascade_C" ? "BFloat16" : null;
  if (!format || format === "BFloat16" && state.exactBf16) return null;
  const trial = source.targets.find(t => t.available && t.format === format)?.stageTrial;
  return trial?.architecture === source.architecture && trial.format === format && trial.tested === 6 &&
    validPrecisionTrial(trial) ? trial : null;
}
function validPrecisionTrial(trial) {
  const source = state.source;
  const destination = byId("destination-app").value;
  if (!trial || state.mode !== "exact" || state.sourceChanged || state.pins.size || usingAudioDetail() ||
      source.container !== "Safetensors" || source.shards !== 1 ||
      (destination && destination !== "comfyUi")) return false;
  return trial.identical === trial.tested && validTrialIdentity(trial);
}
function validTrialIdentity(trial) {
  // Only the host binds a trial to a source digest. Never infer matches from a filename or family.
  if (!["Float16", "BFloat16"].includes(trial.format) || !Number.isSafeInteger(trial.tested) ||
      trial.tested <= 0 ||
      ![trial.runtime, trial.device].every(value => typeof value === "string" && value.trim()) ||
      ![trial.sourceSha256, trial.artifactSha256].every(hash => typeof hash === "string" && /^[0-9a-f]{64}$/i.test(hash)) ||
      trial.sourceSha256.toLowerCase() === trial.artifactSha256.toLowerCase()) return false;
  return true;
}
function renderOptions() {
  if (!state.source) return;
  const list = byId("options");
  const oldFocus = list.contains(document.activeElement) ? document.activeElement.dataset.format : undefined;
  list.replaceChildren();
  const { maximumBytes: bytesLimit, bFloat16Vae, adaptiveVae, roundQ8FallbackToFp16, roundFp8FallbackToFp16, exactBf16 } = draft();
  list.dataset.exactBf16 = String(!!exactBf16);
  list.dataset.audioDetail = String(usingAudioDetail());
  list.dataset.smallQ8 = String(!!roundQ8FallbackToFp16);
  list.dataset.compactFp8 = String(!!roundFp8FallbackToFp16);
  list.dataset.bf16Vae = String(!!(bFloat16Vae || adaptiveVae));
  const trial = manualVaeEvidence();
  list.dataset.vaeTrial = trial?.format ?? "";
  const stage = manualStageEvidence();
  list.dataset.stageTrial = stage?.format ?? "";
  const app = selectedDestinationApp();
  const available = state.source.targets.filter(t => t.available)
    .map(target => ({ target, match: app ? assessFormat(app, target.format, bFloat16Vae || adaptiveVae) : null }));
  let compatibilitySummary = "";
  if (app && available.length) {
    available.sort((a, b) => a.match.order - b.match.order);
    const documented = available.filter(item => item.match.status === "supported").length;
    const conditional = available.filter(item => item.match.status === "conditional").length;
    compatibilitySummary = documented ? `${documented} documented ${documented === 1 ? "match" : "matches"}` :
      "No documented direct match";
    if (conditional) compatibilitySummary += ` · ${conditional} with requirements`;
  }
  set("destination-app-summary", compatibilitySummary);
  for (const { target: t, match } of available) {
    // The inspection estimate excludes extra rounding. Only the current plan knows which layers are pinned.
    let estimate = t.estimatedBytes;
    if (roundQ8FallbackToFp16 && t.format === "Q8_0")
      estimate = state.plan?.roundQ8FallbackToFp16 ? state.plan.outputBytes : null;
    if (roundFp8FallbackToFp16 && t.format === "ScaledFp8")
      estimate = state.plan?.roundFp8FallbackToFp16 ? state.plan.outputBytes : null;
    if (exactBf16 && t.format === "BFloat16")
      estimate = state.plan?.exactBf16 ? state.plan.outputBytes : null;
    if (list.dataset.audioDetail === "true" && t.format === state.format)
      estimate = state.plan?.target?.format === t.format ? state.plan.outputBytes : null;
    const outside = state.source.kind !== "LanguageModel" && bytesLimit !== null && estimate > bytesLimit;
    const row = button("", () => selectFormat(t.format), "target" + (outside ? " outside" : ""));
    row.dataset.format = t.format;
    row.setAttribute("aria-pressed", String(state.mode === "exact" && state.format === t.format));
    row.title = t.runtime + (outside ? " · Outside the size limit" : "");
    const meter = tag("meter");
    meter.max = state.source.sourceBytes;
    meter.value = estimate ?? 0;
    if (estimate === null) meter.setAttribute("aria-valuetext", "Waiting for size estimate");
    meter.setAttribute("aria-label", t.label + " estimated size");
    const label = tag("span", t.label);
    const detail = tag("small", match?.label ?? t.runtime, "secondary");
    if (match) detail.dataset.compatibility = match.status;
    label.append(detail);
    row.append(label, meter, tag("code", formatBytes(estimate)));
    if (match?.reason) row.append(tag("small", match.reason, "compatibility-reason secondary"));
    if (stage && t.format === stage.format) {
      const result = tag("small", `All ${stage.tested} test images matched exactly for this file in ` +
        `${stage.runtime} on ${stage.device}. Other workflows may differ.`, "compatibility-reason");
      result.dataset.stageTrial = stage.format;
      row.append(result);
    }
    if (trial && t.format === trial.format) {
      const limit = trial.otherContextsDiffer ? "A CPU comparison showed differences." :
        "Other setups may give different results.";
      const result = tag("small", `${trial.identical} of ${trial.tested} test images matched exactly for this VAE in ` +
        `${trial.runtime} on ${trial.device}. ${limit}`, "compatibility-reason");
      result.dataset.vaeTrial = trial.format;
      row.append(result);
    }
    list.append(row);
    if (oldFocus === t.format) row.focus({ preventScroll: true });
  }
  if (!list.childElementCount) list.append(tag("p", "This source has no eligible lower-precision export.", "secondary"));
  const unavailable = state.source.targets.filter(t => !t.available);
  const reasons = byId("unavailable-list");
  reasons.replaceChildren();
  for (const item of unavailable) reasons.append(tag("li", item.label + " · " + item.reason));
  byId("unavailable").hidden = !unavailable.length;
  set("unavailable-count", unavailable.length || "");
}
function renderPlanCompatibility() {
  const app = selectedDestinationApp();
  const format = state.plan?.target?.format;
  const notice = byId("plan-compatibility");
  notice.hidden = !app || !format;
  if (notice.hidden) {
    notice.textContent = "";
    delete notice.dataset.compatibility;
    return;
  }
  const match = assessFormat(app, format, state.plan.bFloat16Vae || state.plan.adaptiveVae);
  notice.dataset.compatibility = match.status;
  const explain = state.mode === "budget" || state.plan.bFloat16Vae || state.plan.adaptiveVae;
  notice.textContent = `${app.name} · ${match.label}` + (explain && match.reason ? ` · ${match.reason}` : "");
}
function renderPins() {
  const pins = byId("pin-list");
  pins.replaceChildren();
  if (!state.pins.size && !offersVae()) pins.append(tag("small", "Pin a tensor or a layer prefix to preserve it.", "secondary"));
  for (const pin of state.pins) {
    const chip = button(pin + " ×", () => { state.pins.delete(pin); renderPins(); schedulePlan(); }, "chip");
    chip.setAttribute("aria-label", "Remove pin " + pin);
    pins.append(chip);
  }
}
function embeddedVae(source) {
  if (source?.kind !== "Checkpoint" || source.container !== "Safetensors") return [];
  const target = source.targets.find(t => t.available && t.format === "Float16");
  if (!target) return [];
  const tensors = (source.tensors ?? []).filter(t => t.name.startsWith(vaePrefix) &&
    (t.dtype === "F32" || t.dtype === "F64") && t.bytes > 0 && !/\.(alpha|scale|rank)$/i.test(t.name));
  if (target.convertedTensors <= tensors.length) return [];
  return tensors.some(t => t.dtype === "F32" && t.name.endsWith(".weight")) ? tensors : [];
}
function offersVae() {
  return !state.sourceChanged && state.mode === "exact" && state.format === "Float16" && state.vaeTensors.length > 0;
}
function supportsBf16Vae(pins) {
  if (state.sourceChanged || !state.vaeTensors.length) return false;
  const tensors = state.source.tensors;
  return !tensors.some(t => t.name.startsWith(vaePrefix) && t.dtype === "F16") &&
    tensors.some(t => !t.name.startsWith(vaePrefix) && t.name.endsWith(".weight") && t.bytes > 0 &&
      (t.dtype === "F32" || t.dtype === "F64") && !pins.some(pin => t.name.startsWith(pin)));
}
function overlapsVae(pins) {
  return pins.some(pin => pin.startsWith(vaePrefix) || vaePrefix.startsWith(pin));
}
function offersBf16Vae() {
  return offersVae() && byId("depth").value !== "Fidelity" && supportsBf16Vae([...state.pins]);
}
function usingBf16Vae() {
  return state.bFloat16Vae && offersBf16Vae() && !state.keepVae && !overlapsVae([...state.pins]);
}
function vaeMode(settings) {
  return settings.adaptiveVae ? "adaptive" : settings.guardVaeRounding ? "guard" : "standard";
}
function supportsVaeRounding(pins) {
  const source = state.source;
  if (!source || state.sourceChanged || source.alreadyQuantized || source.container !== "Safetensors" ||
      !["Vae", "Checkpoint"].includes(source.kind)) return false;
  const standalone = source.kind === "Vae";
  if (standalone ? pins.length : overlapsVae(pins)) return false;
  const tensors = (source.tensors ?? []).filter(t => standalone || t.name.startsWith(vaePrefix));
  return tensors.some(t => t.dtype === "F32" && t.bytes > 0 && t.name.endsWith(".weight")) &&
    !tensors.some(t => ["F64", "F16", "BF16"].includes(t.dtype));
}
function offersVaeRounding() {
  return state.mode === "exact" && state.format === "Float16" && byId("depth").value !== "Fidelity" &&
    !state.keepVae && !state.bFloat16Vae && supportsVaeRounding([...state.pins]);
}
function checkpointVaeHelp() {
  const source = state.source;
  const trial = source?.targets.find(t => t.available && t.format === "Float16")?.checkpointTrial;
  if (!offersBf16Vae() || source.kind !== "Checkpoint" || source.alreadyQuantized ||
      !validPrecisionTrial(trial) || trial.format !== "Float16" || trial.bFloat16Vae !== true ||
      trial.architecture !== source.architecture || trial.tested !== 30 ||
      !Number.isSafeInteger(trial.savedVsOriginalVaeBytes) || trial.savedVsOriginalVaeBytes <= 0)
    return "Use only if your app runs the VAE in BF16. This can preserve fine details at about the size of a standard FP16 export.";
  return `With this file, all ${trial.tested} test images matched the original exactly in ${trial.runtime} on ` +
    `${trial.device}. BF16 saved ${formatBytes(trial.savedVsOriginalVaeBytes)} compared with keeping the original VAE. ` +
    "Use only if your app runs the VAE in BF16. Other workflows may differ.";
}
// This is a group of ordinary precision locks, independent of recorded results.
// The host can match evidence only after verifying the actual input and export.
const aceDetailNames = Array.from({ length: 32 }, (_, layer) =>
  ["cross_attn", "self_attn"].flatMap(attention => ["k", "v"].map(role =>
    `decoder.layers.${layer}.${attention}.${role}_proj.weight`))).flat().sort();
function aceDetailLocks(source) {
  if (source.kind !== "DiffusionModel" || source.container !== "Safetensors" || source.alreadyQuantized !== false ||
      source.shards !== 1 || source.sourceBytes !== 9_974_719_930 || source.tensorCount !== 829 ||
      !Array.isArray(source.tensors) || source.tensors.length !== 829 ||
      !source.targets.some(t => t.available && t.format === "Int8ConvRot" && t.convertedTensors === 352)) return [];
  const shapes = new Map();
  let bytes = 0;
  for (const t of source.tensors) {
    if (t?.dtype !== "BF16" || typeof t.name !== "string" || !t.name || shapes.has(t.name) ||
        !Array.isArray(t.shape) || t.shape.length < 1 || t.shape.length > 3 ||
        !t.shape.every(n => Number.isSafeInteger(n) && n > 0) || !Number.isSafeInteger(t.bytes) ||
        t.bytes !== t.shape.reduce((size, n) => size * n, 2)) return [];
    shapes.set(t.name, t.shape.join("x"));
    bytes += t.bytes;
  }
  if (bytes !== 9_974_621_452 || aceDetailNames.some(k => shapes.get(k) !== "1024x2560")) return [];
  for (let i = 0; i < 32; i++) {
    const prefix = `decoder.layers.${i}.`;
    for (const attention of ["cross_attn", "self_attn"]) {
      if (shapes.get(prefix + attention + ".q_proj.weight") !== "4096x2560" ||
          shapes.get(prefix + attention + ".o_proj.weight") !== "2560x4096") return [];
    }
    if (shapes.get(prefix + "mlp.gate_proj.weight") !== "9728x2560" ||
        shapes.get(prefix + "mlp.up_proj.weight") !== "9728x2560" ||
        shapes.get(prefix + "mlp.down_proj.weight") !== "2560x9728") return [];
  }
  // Preserve matches prefixes. A name must not also lock another tensor.
  const names = [...shapes.keys()].sort();
  const locks = new Set(aceDetailNames);
  return names.some((k, i) => locks.has(k) && names[i + 1]?.startsWith(k)) ? [] : aceDetailNames;
}
function audioDetailLocks(source) {
  if (source?.architecture === "ace1.5") return aceDetailLocks(source);
  // The host verifies the entire H3 name/shape layout, including 16-bit copies.
  // This experiment applies only to the original, fully FP32 version.
  if (source?.kind !== "Vae" || source.architecture !== "minimax_h3_audio_vae" ||
      source.container !== "Safetensors" || source.shards !== 1 || source.alreadyQuantized !== false ||
      source.tensorCount !== 917 || !Array.isArray(source.tensors) || source.tensors.length !== 917) return [];
  const tensors = source.tensors;
  if (!tensors.every(t => t?.dtype === "F32" && typeof t.name === "string" &&
      Number.isSafeInteger(t.bytes) && t.bytes > 0)) return [];
  const names = tensors.map(t => t.name).sort();
  const selected = tensors.filter(({ name }) => name.endsWith(".filter") ||
    name.startsWith("decoder.") && name.endsWith(".beta") ||
    name.startsWith("encoder.") && name.endsWith(".bias") ||
    name.startsWith("encoder.block.0.") || name.startsWith("mean_proj.") || name.startsWith("dec_in_proj.") ||
    name === "latents_mean" || name === "latents_std" ||
    name.startsWith("pre_block.") && name !== "pre_block.attn.qkv.weight");
  const locks = new Set(selected.map(t => t.name));
  // Preserve matches prefixes. A full tensor name must never reach an unselected neighbor.
  if (locks.size !== 446 || new Set(names).size !== 917 ||
      selected.reduce((bytes, t) => bytes + t.bytes, 0) !== 195872 * 4 ||
      names.some((name, i) => locks.has(name) && names[i + 1]?.startsWith(name))) return [];
  return [...locks].sort();
}
function offersAudioDetail() {
  return !state.sourceChanged && state.audioLocks.length > 0 && state.mode === "exact" &&
    (state.source.architecture === "ace1.5" ? state.format === "Int8ConvRot" : ["Float16", "BFloat16"].includes(state.format)) &&
    state.source.targets.some(t => t.available && t.format === state.format);
}
function audioConflict(restoring = false) {
  if (state.source?.architecture === "ace1.5") {
    if (byId("depth").value !== "Deep") return "Choose Weight comparison to preserve audio detail.";
    if (byId("float-matmul").checked) return "Turn off floating-point activations to preserve audio detail.";
    if (state.pins.size && !(restoring && state.pins.size === aceDetailNames.length &&
        aceDetailNames.every(k => state.pins.has(k)))) return "Clear manual pins to use this group of precision locks.";
    if (byId("requantize").checked || state.vaeRounding !== "standard" || state.exactBf16 ||
        state.bFloat16Vae || state.keepVae || state.roundQ8FallbackToFp16 || state.languageCalibration)
      return "Use the original BF16 ACE-Step weights with standard INT8 ConvRot settings.";
    return "";
  }
  if (state.vaeRounding !== "standard" || state.exactBf16) return "Use standard rounding to preserve audio detail.";
  if (!["Quick", "Deep", "Thorough"].includes(byId("depth").value) || byId("requantize").checked ||
      state.bFloat16Vae || state.keepVae || state.roundQ8FallbackToFp16 || state.languageCalibration)
    return "Choose a standard FP16 or BF16 conversion method to preserve audio detail.";
  if (new Set([...state.audioLocks, ...state.pins]).size > 512)
    return "Remove some manual pins to stay within the 512 precision lock limit.";
  return "";
}
function usingAudioDetail() {
  return state.audioDetail && offersAudioDetail() && !audioConflict();
}
function aceAudioRecipe(recipe) {
  return recipe.target === "Int8ConvRot" && recipe.depth === "Deep" && !recipe.gpuFit &&
    !recipe.fullPrecisionMatmul?.length && !recipe.requantize && !recipe.allowRequantization &&
    Array.isArray(recipe.preserve) && recipe.preserve.length === aceDetailNames.length &&
    [...recipe.preserve].sort().every((k, i) => k === aceDetailNames[i]);
}
function audioRecipe(pins) {
  // Older recipes only store effective locks. Recognize this group by its specific
  // H3 parameters before trying to apply it to an unrelated model.
  return pins?.length >= 446 && ["latents_mean", "latents_std", "pre_block.attn.zero_k_bias",
    "decoder.activation_post.upsample.filter", "dec_in_proj.weight"].every(name => pins.includes(name)) &&
    pins.filter(name => name.endsWith(".filter")).length >= 254;
}
function renderAudioDetail() {
  const control = byId("audio-detail");
  const offered = offersAudioDetail();
  const conflict = offered ? audioConflict() : "";
  byId("audio-detail-setting").hidden = !offered;
  control.checked = usingAudioDetail();
  control.disabled = !offered || state.running || !!conflict;
  set("audio-detail-help", conflict || (state.source?.architecture === "ace1.5"
    ? "Keeps 128 ACE-Step key and value weights in BF16. Adds about 320 MiB. Tested with Weight comparison on CPU. Results may vary."
    : "Keeps selected audio filters and other small parts of this MiniMax H3 model at full precision. Adds about 0.4 MB."));
}
function precisionPins() {
  if (state.source?.kind === "LanguageModel") return [];
  const pins = new Set(state.pins);
  if (usingAudioDetail()) for (const name of state.audioLocks) pins.add(name);
  if (offersVae() && state.keepVae) pins.add(vaePrefix);
  return [...pins];
}
function renderVae() {
  const rounding = byId("vae-rounding");
  const available = offersVaeRounding();
  byId("vae-rounding-setting").hidden = !available;
  rounding.disabled = !available || state.running || usingAudioDetail();
  rounding.value = available ? state.vaeRounding : "standard";
  set("vae-rounding-help", usingAudioDetail() ? "Turn off Preserve audio detail to change rounding." : rounding.value === "adaptive"
    ? "Use only if your app loads mixed weights and runs the VAE in BF16. Tensors that need BF16 keep it."
    : rounding.value === "guard"
      ? "Stores FP16 and reduces rounding changes in apps that run the VAE in BF16. Some tiny weights may still change."
      : "Keep Standard if you don’t know which precision your app uses.");
  const enabled = offersVae();
  const control = byId("preserve-vae");
  const hybrid = byId("bf16-vae");
  const selected = usingBf16Vae();
  const locked = state.keepVae || overlapsVae([...state.pins]);
  byId("bf16-vae-setting").hidden = !offersBf16Vae();
  hybrid.checked = selected;
  hybrid.disabled = state.running || byId("bf16-vae-setting").hidden || locked;
  set("bf16-vae-help", locked ? "Clear the original VAE setting and any VAE pins to try BF16." : checkpointVaeHelp());
  byId("preserve-vae-setting").hidden = !enabled;
  control.checked = false;
  control.disabled = true;
  if (!enabled) return;
  const pins = [...state.pins];
  const extra = state.vaeTensors.filter(t => !pins.some(prefix => t.name.startsWith(prefix)))
    .reduce((sum, t) => sum + t.bytes * (t.dtype === "F32" ? 0.5 : 0.75), 0);
  const complete = state.source.tensors.length === state.source.tensorCount;
  const covered = pins.some(prefix => vaePrefix.startsWith(prefix)) || (complete && extra === 0);
  control.checked = state.keepVae || covered;
  control.disabled = state.running || covered || selected;
  const size = complete && extra > 0 ? " Adds about " + formatBytes(extra) + " to the file." : "";
  set("preserve-vae-help", selected ? "Turn off the BF16 option to keep the original VAE." :
    covered ? "Your other pins already keep the VAE at its original precision." :
    "The VAE turns model output into an image. Keeping it unchanged can preserve fine details." + size);
}
function copiesPackedCompanions() {
  const source = state.source;
  return state.mode === "exact" && state.format === "Int8ConvRot" && !state.sourceChanged &&
    source?.kind === "Checkpoint" && source.architecture === "SD3" && source.container === "Safetensors" &&
    source.alreadyQuantized === true && source.targets.some(target => target.format === state.format &&
      target.available === true && target.copiesPackedCompanions === true);
}
function confirmsCompanionPlan(plan, payload) {
  const target = plan.target;
  if (!copiesPackedCompanions()) return (target?.copiesPackedCompanions ?? false) === false;
  return target?.copiesPackedCompanions === true && target.available === true && target.format === "Int8ConvRot" &&
    target.format === payload.target && !payload.requantize && !plan.gpuFit && !payload.gpuFit &&
    ["Quick", "Deep", "Thorough"].includes(payload.depth) && plan.depth === payload.depth &&
    Number.isSafeInteger(target.convertedTensors) && target.convertedTensors > 0 &&
    Number.isSafeInteger(plan.outputBytes) && plan.outputBytes > 0 && plan.outputBytes < state.source.sourceBytes &&
    target.estimatedBytes === plan.outputBytes && Array.isArray(plan.preserved) &&
    JSON.stringify([...plan.preserved].sort()) === JSON.stringify([...payload.preserve].sort());
}
function renderControls() {
  const copy = copiesPackedCompanions();
  const permission = byId("requantize");
  if (copy) permission.checked = false;
  byId("requantize-label").hidden = !state.source?.alreadyQuantized || copy;
  const runnable = !!state.plan && !state.sourceChanged &&
    (copy ? confirmsCompanionPlan(state.plan, draft()) : !state.source?.alreadyQuantized || permission.checked);
  byId("run").disabled = state.running || !runnable;
  const isPending = isPendingExport(byId("export-name").value.trim());
  set("run", isPending ? "Resume" : state.mode === "fit" ? "Benchmark & export" : "Convert");
  byId("pause").hidden = !state.running;
  byId("progress-pause").hidden = !state.running;
  byId("open").disabled = state.running;
  for (const id of ["open-online", "open-tiny", "merge-shards", "resume-download", "probe-comfy", "choose-comfy-profile", "reload-source"])
    byId(id).disabled = state.running;
  byId("verify-source-comfy").disabled = state.running || state.sourceChanged;
  byId("open-folder").disabled = state.running;
  byId("choose-destination").disabled = state.running;
  byId("destination-app").disabled = state.running;
  byId("import-workflow").disabled = state.running;
  byId("choose-language-calibration").disabled = state.running;
  byId("clear-language-calibration").disabled = state.running;
  renderAudioDetail();
  renderVae();
  renderQ8Fallback();
  renderFp8Compact();
  renderExactBf16();
  renderNvFp4Methods();
  byId("float-matmul-label").hidden = !allowsFloatMatmul();
  byId("float-matmul").disabled = state.running;
  const weightFormat = state.format === "Int4ConvRot" ? "INT4" : "INT8";
  const projections = state.floatMatmulWeights?.length;
  set("float-matmul-help", projections
    ? `Uses floating-point activations for ${projections.toLocaleString()} selected projection${projections === 1 ? "" : "s"} and keeps their ${weightFormat} weights.`
    : `Keeps ${weightFormat} weights. Compatible loaders may use more time and VRAM.`);
  renderPlanCompatibility();
}
// The two NVFP4 methods use the direct conversion path plus a per-block search.
// Keep these menu values local. Saved requests and the host always use Quick.
function nvFp4Label(search) {
  return search === "Mse" ? "Block search" : search === "Balance" ? "Block search + balance" : "";
}
function supportsNvFp4Search() {
  const s = state.source;
  return !state.sourceChanged && s?.container === "Safetensors" && s.kind !== "LanguageModel" &&
    s.alreadyQuantized === false && s.targets.some(t => t.available && t.format === "NvFp4");
}
function offersNvFp4Search() {
  return state.mode === "exact" && state.format === "NvFp4" && supportsNvFp4Search();
}
function selectedNvFp4Search() {
  const method = byId("depth").value;
  return method === "NvMse" ? "Mse" : method === "NvBalance" ? "Balance" : null;
}
function checkNvFp4Recipe(recipe) {
  const search = recipe.nvFp4Search ?? "Standard";
  if (search !== "Standard" && (!nvFp4Label(search) || !supportsNvFp4Search() ||
      recipe.target !== "NvFp4" || recipe.depth !== "Quick" || !["Auto", "Cpu"].includes(recipe.device) ||
      recipe.gpuFit || recipe.requantize || recipe.languageCalibration || recipe.preferTestedComfyUi ||
      recipe.fullPrecisionMatmul?.length || recipe.bFloat16Vae || recipe.guardVaeRounding || recipe.adaptiveVae ||
      recipe.roundQ8FallbackToFp16 || recipe.roundFp8FallbackToFp16 || recipe.exactBf16))
    throw new Error("NVFP4 block search needs an original model and Automatic or CPU conversion.");
}
function renderNvFp4Methods() {
  const depth = byId("depth");
  const offered = offersNvFp4Search();
  const cpu = ["Auto", "Cpu"].includes(byId("device").value);
  const selected = selectedNvFp4Search();
  for (const search of ["Mse", "Balance"]) {
    const option = depth.querySelector(`[value="Nv${search}"]`);
    option.hidden = !offered;
    // Keep the user's choice visible if the device changes. Planning will explain the conflict.
    option.disabled = !offered || (!cpu && selected !== search);
  }
  byId("nvfp4-help").hidden = !offered;
  set("nvfp4-help", !offered ? "" : !cpu ? "Choose Automatic or CPU to try experimental block search." :
    selected === "Mse" ? "Experimental. Tests several ways to store each group of 16 weights and keeps the closest match. This takes extra CPU time." :
    selected === "Balance" ? "Experimental. Tries to keep each group of 16 weights close to its original average and strength. This takes extra CPU time." :
    "Two experimental block search methods can reduce rounding errors at the same file size. Results vary by model.");
}
function supportsExactBf16() {
  const s = state.source;
  return !state.sourceChanged && s?.container === "Safetensors" && s.alreadyQuantized === false &&
    s.targets.some(t => t.available && t.format === "BFloat16") &&
    Array.isArray(s.tensors) && (s.tensors.length < s.tensorCount || s.tensors.some(t => t.dtype === "F32" && t.bytes > 0 &&
      !/\.(alpha|scale|rank)$/i.test(t.name)));
}
function manualBf16() {
  return state.mode === "exact" && state.format === "BFloat16";
}
function renderExactBf16() {
  const control = byId("exact-bf16");
  const offered = manualBf16() && supportsExactBf16();
  byId("exact-bf16-setting").hidden = !offered;
  control.checked = offered && state.exactBf16;
  const supported = byId("depth").value !== "Fidelity";
  control.disabled = !offered || state.running || usingAudioDetail() || (!supported && !control.checked);
  set("exact-bf16-help", usingAudioDetail() ? "Turn off Preserve audio detail to use this option." : supported ?
    "Checks every value in each unlocked FP32 tensor. If even one would change, the whole tensor stays in FP32. This can take a while." :
    "Choose a method other than Runtime fidelity to check for exact BF16 storage.");
}
function supportsQ8Fallback() {
  const s = state.source;
  // Inspection checks the whole layout, including tensors outside the desktop preview.
  return !state.sourceChanged && s?.kind === "DiffusionModel" && s.container === "Safetensors" &&
    s.alreadyQuantized === false && s.targets.some(t => t.available && t.format === "Q8_0" &&
      Number.isSafeInteger(t.q8FallbackTensors) && t.q8FallbackTensors > 0);
}
function allowsQ8Fallback(depth, device) {
  return depth === "Quick" && ["Auto", "Cpu"].includes(device);
}
function offersQ8Fallback() {
  return state.mode === "exact" && state.format === "Q8_0" && supportsQ8Fallback();
}
function canRoundQ8Fallback() {
  return offersQ8Fallback() && allowsQ8Fallback(byId("depth").value, byId("device").value) &&
    !byId("requantize").checked && !state.languageCalibration;
}
function renderQ8Fallback() {
  const control = byId("q8-small");
  byId("q8-small-setting").hidden = !offersQ8Fallback();
  const allowed = canRoundQ8Fallback();
  control.disabled = state.running || !allowed;
  control.checked = allowed && state.roundQ8FallbackToFp16;
  let saving = "";
  if (control.checked && state.plan?.roundQ8FallbackToFp16 && !state.pins.size) {
    const standard = state.source.targets.find(t => t.format === "Q8_0")?.estimatedBytes;
    if (Number.isSafeInteger(standard) && standard > state.plan.outputBytes)
      saving = " Saves about " + formatBytes(standard - state.plan.outputBytes) + " compared with direct Q8_0.";
  }
  set("q8-small-help", allowed ?
    "Rounds FP32 weights outside Q8_0 to FP16. This can change image details. Pinned weights keep their original precision." + saving :
    "Choose Direct conversion with Automatic or CPU to use this option.");
}
function fp8CompactTarget() {
  const s = state.source;
  // The core inspects the complete layout. Never infer eligibility from an architecture label alone.
  if (state.sourceChanged || s?.kind !== "DiffusionModel" || s.container !== "Safetensors" ||
      !["SD15", "SD20"].includes(s.architecture) || s.alreadyQuantized !== false ||
      !Array.isArray(s.tensors) || !s.tensors.every(t => ["F32", "F16"].includes(t?.dtype)) ||
      !s.tensors.some(t => t.dtype === "F32")) return null;
  return s.targets.find(t => t.format === "ScaledFp8" && t.available === true &&
    Number.isSafeInteger(t.roundedFp8FallbackTensors) && t.roundedFp8FallbackTensors > 0);
}
function offersFp8Compact() {
  return state.mode === "exact" && state.format === "ScaledFp8" && !!fp8CompactTarget();
}
function canRoundFp8Fallback() {
  return offersFp8Compact() && byId("depth").value === "Deep" && ["Auto", "Cpu"].includes(byId("device").value) &&
    !byId("requantize").checked && !state.languageCalibration;
}
function checkFp8Recipe(recipe) {
  if (recipe.roundFp8FallbackToFp16 === undefined || recipe.roundFp8FallbackToFp16 === false) return;
  if (recipe.roundFp8FallbackToFp16 !== true || !fp8CompactTarget() || recipe.target !== "ScaledFp8" ||
      recipe.depth !== "Deep" || !["Auto", "Cpu"].includes(recipe.device) || recipe.gpuFit ||
      recipe.requantize || recipe.allowRequantization || recipe.languageCalibration != null || recipe.evaluationBase != null ||
      !["Unknown", "DiffusionModel"].includes(recipe.kindHint ?? "Unknown") ||
      recipe.preferTestedComfyUi || recipe.fullPrecisionMatmul?.length || recipe.bFloat16Vae ||
      recipe.guardVaeRounding || recipe.adaptiveVae || recipe.exactBf16 || recipe.roundQ8FallbackToFp16 ||
      recipe.exactFp16Copies || recipe.keepFp16 != null || (recipe.nvFp4Search ?? "Standard") !== "Standard")
    throw new Error("FP8 Compact needs a standalone SD 1.x or 2.x model, Scaled FP8, Weight comparison and Automatic or CPU without other precision options.");
}
function renderFp8Compact() {
  const control = byId("fp8-compact");
  const allowed = canRoundFp8Fallback();
  byId("fp8-compact-setting").hidden = !offersFp8Compact();
  control.disabled = !allowed || state.running;
  control.checked = allowed && state.roundFp8FallbackToFp16;
  let detail = "";
  if (control.checked && state.plan?.roundFp8FallbackToFp16) {
    const count = state.plan.target.roundedFp8FallbackTensors;
    detail = " Rounds " + count.toLocaleString() + (count === 1 ? " tensor." : " tensors.");
    const direct = fp8CompactTarget().estimatedBytes;
    if (!state.pins.size && Number.isSafeInteger(direct) && direct > state.plan.outputBytes)
      detail += " Saves about " + formatBytes(direct - state.plan.outputBytes) + " compared with standard FP8.";
  }
  set("fp8-compact-help", allowed ?
    "Rounds unpinned FP32 weights and biases outside FP8 to FP16. This loses precision and may change image details. " +
    "Tested for disk savings on SD 1.5 and SD 2.1 with FP16 fallback. Speed and quality can vary." + detail :
    "Choose Weight comparison with Automatic or CPU to use FP8 Compact.");
}
function confirmsFp8Plan(plan, payload) {
  if ((plan.roundFp8FallbackToFp16 ?? false) !== (payload.roundFp8FallbackToFp16 ?? false)) return false;
  if (!payload.roundFp8FallbackToFp16) return true;
  const target = plan.target, original = fp8CompactTarget();
  return canRoundFp8Fallback() && target?.format === "ScaledFp8" && target.available === true &&
    plan.depth === "Deep" && !plan.gpuFit && !plan.testedRecipe && !plan.fullPrecisionMatmul?.length &&
    Number.isSafeInteger(target.roundedFp8FallbackTensors) && target.roundedFp8FallbackTensors > 0 &&
    Number.isSafeInteger(target.convertedTensors) && target.convertedTensors > target.roundedFp8FallbackTensors &&
    target.roundedFp8FallbackTensors <= original.roundedFp8FallbackTensors &&
    Number.isSafeInteger(plan.outputBytes) && plan.outputBytes > 0 && plan.outputBytes === target.estimatedBytes &&
    (payload.preserve.length > 0 || plan.outputBytes < original.estimatedBytes) &&
    Array.isArray(plan.preserved) && JSON.stringify([...plan.preserved].sort()) === JSON.stringify([...payload.preserve].sort());
}
function allowsFloatMatmul() {
  return state.mode === "exact" && state.source?.kind !== "LanguageModel" &&
    ["Int8", "Int8ConvRot", "Int4ConvRot"].includes(state.format) && ["Quick", "Deep", "Thorough"].includes(byId("depth").value);
}
function selectFormat(format) {
  if ((format === "Int4ConvRot") !== (state.format === "Int4ConvRot")) {
    // A saved layer list can name weights that the new format must leave unpacked.
    state.floatMatmulWeights = null;
    byId("float-matmul").checked = false;
  }
  state.exactLimit = false;
  state.mode = "exact";
  state.format = format;
  byId("export-name").value = defaultName();
  renderWorkbench();
  schedulePlan();
}
function draft() {
  const search = offersNvFp4Search() && selectedNvFp4Search();
  const raw = Number(byId("budget-value").value) * gib;
  const vram = Math.round(Number(byId("vram-budget").value) * gib);
  const width = Number(byId("workload-width").value);
  const height = Number(byId("workload-height").value);
  const cpuThreads = Number(byId("cpu-threads").value) || null;
  const gpuDevices = Number(byId("gpu-devices").value) || null;
  const payload = {
    exportName: byId("export-name").value.trim(),
    target: state.mode === "exact" ? state.format : "Auto",
    depth: state.mode === "fit" ? "Fidelity" : search ? "Quick" : byId("depth").value, device: byId("device").value,
    ...(search ? { nvFp4Search: search } : {}),
    maximumBytes: (state.mode === "budget" || state.exactLimit) && Number.isSafeInteger(Math.round(raw)) && Math.round(raw) > 0 ? Math.round(raw) : null,
    preserve: precisionPins(),
    ...(usingBf16Vae() ? { bFloat16Vae: true } : {}),
    ...(state.exactBf16 && manualBf16() ? { exactBf16: true } : {}),
    ...(state.roundQ8FallbackToFp16 && canRoundQ8Fallback() ? { roundQ8FallbackToFp16: true } : {}),
    ...(state.roundFp8FallbackToFp16 && canRoundFp8Fallback() ? { roundFp8FallbackToFp16: true } : {}),
    ...(offersVaeRounding() && state.vaeRounding === "guard" ? { guardVaeRounding: true } : {}),
    ...(offersVaeRounding() && state.vaeRounding === "adaptive" ? { adaptiveVae: true } : {}),
    requantize: !copiesPackedCompanions() && byId("requantize").checked,
    fullPrecisionMatmul: allowsFloatMatmul() && byId("float-matmul").checked ? (state.floatMatmulWeights ?? ["*"]) : null,
    languageCalibration: byId("language-calibration").hidden ? null : state.languageCalibration,
    resources: cpuThreads || gpuDevices ? { cpuThreads, gpuDevices } : null,
    gpuFit: state.mode === "fit" ? { maximumVramBytes: Number.isSafeInteger(vram) ? vram : 0, width, height,
      lowDisk: byId("low-disk-fit").checked, ...samplingDraft(),
      ...(state.fitTrialRecipes ? { trialRecipes: state.fitTrialRecipes } : {}) } : null
  };
  const source = state.source;
  if (state.mode === "budget" && byId("destination-app").value === "comfyUi" &&
      !state.sourceChanged && source?.container === "Safetensors" && source.shards === 1 && !source.alreadyQuantized &&
      ["Checkpoint", "DiffusionModel", "Vae"].includes(source.kind) && payload.maximumBytes > 0 &&
      ["Quick", "Deep", "Thorough"].includes(payload.depth) && !payload.preserve.length && !payload.bFloat16Vae &&
      !payload.languageCalibration &&
      !payload.fullPrecisionMatmul && vaeMode(payload) === "standard") payload.preferTestedComfyUi = true;
  return payload;
}
function confirmsAudioPlan(plan, payload) {
  if (plan.target?.format !== payload.target || plan.depth !== payload.depth || plan.gpuFit ||
      !Array.isArray(plan.preserved) || JSON.stringify([...plan.preserved].sort()) !== JSON.stringify([...payload.preserve].sort()))
    return false;
  const converted = plan.target.convertedTensors;
  if (state.source.architecture === "ace1.5")
    return aceAudioRecipe(payload) && !plan.fullPrecisionMatmul?.length && plan.target.available === true &&
      converted === 224 && plan.preservedTensors === 605 && plan.outputBytes === 6_246_378_348 &&
      plan.target.estimatedBytes === plan.outputBytes;
  return Number.isSafeInteger(converted) && converted > 0 && converted <= 308 && plan.preservedTensors + converted === 917;
}
function checkPlanPrecision(plan, payload) {
  if (!confirmsCompanionPlan(plan, payload))
    throw new Error("The plan could not confirm that the FP8 text encoder will stay unchanged. Recheck the file and format.");
  if (!confirmsFp8Plan(plan, payload))
    throw new Error("The plan could not confirm FP8 Compact. Check the format and pinned weights.");
  if (usingAudioDetail() && !confirmsAudioPlan(plan, payload))
    throw new Error("The plan did not confirm the audio precision settings. Recheck the conversion.");
  if ((plan.nvFp4Search ?? "Standard") !== (payload.nvFp4Search ?? "Standard") ||
      (payload.nvFp4Search && (plan.target?.format !== "NvFp4" || plan.depth !== "Quick" || plan.gpuFit ||
        !Number.isSafeInteger(plan.outputBytes) || plan.outputBytes <= 0 ||
        !Number.isSafeInteger(plan.target.convertedTensors) || plan.target.convertedTensors <= 0)))
    throw new Error("The proposed NVFP4 method differs from your selection. Recheck your settings.");
  if ((plan.exactBf16 ?? false) !== (payload.exactBf16 ?? false) ||
      (payload.exactBf16 && (plan.target?.format !== "BFloat16" || plan.depth !== payload.depth || plan.gpuFit ||
        !Number.isSafeInteger(plan.outputBytes) || plan.outputBytes <= 0 ||
        !Number.isSafeInteger(plan.target.convertedTensors) || plan.target.convertedTensors <= 0)))
    throw new Error("The proposed conversion could not confirm exact BF16 storage. Recheck your settings.");
  if ((plan.roundQ8FallbackToFp16 ?? false) !== (payload.roundQ8FallbackToFp16 ?? false) ||
      (payload.roundQ8FallbackToFp16 && (plan.target?.format !== "Q8_0" || plan.depth !== "Quick" ||
        plan.gpuFit || !Number.isSafeInteger(plan.outputBytes) || plan.outputBytes <= 0)))
    throw new Error("The proposed conversion differs from your Smaller file setting. Recheck the recipe.");
  const trial = plan.testedRecipe;
  if (trial != null && (!payload.preferTestedComfyUi || !validTrialIdentity(trial) ||
      trial.format !== plan.target?.format || plan.gpuFit || plan.guardVaeRounding ||
      !Array.isArray(plan.candidates) || plan.candidates.length !== 0 ||
      !Number.isSafeInteger(plan.outputBytes) || plan.outputBytes <= 0 || plan.outputBytes > payload.maximumBytes ||
      (trial.bFloat16Vae && (trial.adaptiveVae || state.source.kind !== "Checkpoint")) ||
      (trial.adaptiveVae && !["Checkpoint", "Vae"].includes(state.source.kind)) ||
      ((trial.bFloat16Vae || trial.adaptiveVae) && trial.format !== "Float16")))
    throw new Error("The tested ComfyUI recipe doesn’t match these settings. Check the file and size limit.");
  // Only a matching host-selected recipe can supply precision settings absent from the draft.
  const expected = trial ?? payload;
  if (Boolean(plan.bFloat16Vae) !== Boolean(expected.bFloat16Vae) || vaeMode(plan) !== vaeMode(expected))
    throw new Error("The proposed VAE precision differs from your selection. Recheck your conversion settings.");
}
function testedRecipeNote(plan) {
  const trial = plan.testedRecipe;
  if (!trial) return "No tested ComfyUI recipe matched this file and limit. TensorLathe compared weight errors instead.";
  const variant = trial.bFloat16Vae ? " with a BF16 VAE" : trial.adaptiveVae ? " with adaptive VAE rounding" : "";
  return `Earlier tests of ${plan.target.label}${variant} with this file matched all ${trial.tested} reference images ` +
    `in ${trial.runtime} on ${trial.device}. Your setup may give different results.`;
}
function schedulePlan() {
  clearTimeout(planTimer);
  const revision = ++planRevision;
  state.plan = null;
  state.planAudioDraft = null;
  state.planFp8Draft = null;
  state.planCompanionDraft = null;
  byId("plan-tested-recipe").hidden = true;
  set("plan-tested-recipe");
  if (state.bFloat16Vae && !usingBf16Vae()) {
    state.bFloat16Vae = false;
    notice("Your new settings turned off the experimental BF16 VAE.");
  }
  if (state.vaeRounding !== "standard" && !offersVaeRounding()) {
    state.vaeRounding = "standard";
    notice("Your new settings turned off experimental VAE rounding.");
  }
  if (state.roundQ8FallbackToFp16 && !canRoundQ8Fallback()) {
    state.roundQ8FallbackToFp16 = false;
    notice("Your new settings turned off Smaller file.");
  }
  if (state.roundFp8FallbackToFp16 && !canRoundFp8Fallback()) {
    state.roundFp8FallbackToFp16 = false;
    notice("Your new settings turned off FP8 Compact.");
  }
  if (!manualBf16()) state.exactBf16 = false;
  if (state.audioDetail && !usingAudioDetail()) {
    state.audioDetail = false;
    notice("Your new settings turned off Preserve audio detail.");
  }
  const payload = draft();
  const options = byId("options").dataset;
  if (payload.roundQ8FallbackToFp16 || options.smallQ8 === "true" || payload.exactBf16 || options.exactBf16 === "true" ||
      payload.roundFp8FallbackToFp16 || options.compactFp8 === "true" ||
      state.audioDetail || options.audioDetail === "true" ||
      options.bf16Vae !== String(!!(payload.bFloat16Vae || payload.adaptiveVae)) ||
      options.vaeTrial !== (manualVaeEvidence()?.format ?? "") ||
      options.stageTrial !== (manualStageEvidence()?.format ?? "")) renderOptions();
  byId("candidate-scores").hidden = true;
  const valid = !state.sourceChanged && state.source && state.destination && payload.exportName && payload.target &&
    (payload.target !== "Auto" || payload.maximumBytes || payload.gpuFit);
  set("fit-recipes", "");
  set("plan-summary", !valid ? "" : copiesPackedCompanions() ?
    "Checking that only the image model changes and the FP8 text encoder stays unchanged." :
    payload.exactBf16 ? "Checking which FP32 values can fit exactly in BF16." : payload.preferTestedComfyUi ?
    "Looking for a tested ComfyUI recipe within your size limit…" : "Checking the selected conversion…");
  renderControls();
  if (!valid || state.running) return;
  const paused = state.pendingJob;
  if (isPendingExport(payload.exportName) &&
      (paused.roundFp8FallbackToFp16 ?? false) !== (payload.roundFp8FallbackToFp16 ?? false)) {
    set("plan-summary", "Restore the original FP8 Compact setting to resume, or choose a new export folder name.");
    return;
  }
  try { checkNvFp4Recipe(payload); }
  catch (error) { set("plan-summary", error.message); return; }
  if (isPendingExport(payload.exportName) && (paused.nvFp4Search ?? "Standard") !== (payload.nvFp4Search ?? "Standard")) {
    set("plan-summary", "Restore the original NVFP4 method to resume, or choose a new export folder name.");
    return;
  }
  if (isPendingExport(payload.exportName) && !!paused.exactBf16 !== !!payload.exactBf16) {
    set("plan-summary", "Restore the original BF16 rounding setting to resume, or choose a new export folder name.");
    return;
  }
  if (payload.exactBf16 && (!supportsExactBf16() || payload.depth === "Fidelity")) {
    set("plan-summary", "Exact BF16 needs FP32 weights and a method other than Runtime fidelity.");
    return;
  }
  if (isPendingExport(payload.exportName) && !!paused.roundQ8FallbackToFp16 !== !!payload.roundQ8FallbackToFp16) {
    set("plan-summary", "Restore the original Smaller file setting to resume, or choose a new export folder name.");
    return;
  }
  if (isPendingExport(payload.exportName) && Boolean(paused.preferTestedComfyUi) !== Boolean(payload.preferTestedComfyUi)) {
    set("plan-summary", (paused.preferTestedComfyUi ? "Restore the saved ComfyUI file size settings" :
      "Choose All formats as the destination app") + " to resume, or choose a new export folder name.");
    return;
  }
  if (isPendingExport(payload.exportName) &&
      (Boolean(paused.bFloat16Vae) !== Boolean(payload.bFloat16Vae) || vaeMode(paused) !== vaeMode(payload) ||
       JSON.stringify([...(paused.preserve ?? [])].sort()) !== JSON.stringify([...payload.preserve].sort()))) {
    set("plan-summary", "Restore the original VAE setting and precision pins to resume, or choose a new export folder name.");
    return;
  }
  const audioDraft = usingAudioDetail() ? JSON.stringify(payload) : null;
  const fp8Draft = payload.roundFp8FallbackToFp16 ? JSON.stringify(payload) : null;
  const companionDraft = copiesPackedCompanions() ? JSON.stringify(payload) : null;
  planTimer = setTimeout(async () => {
    try {
      const plan = await rpc("plan", payload);
      if (revision !== planRevision) return;
      if (audioDraft !== (usingAudioDetail() ? JSON.stringify(draft()) : null) ||
          fp8Draft !== (state.roundFp8FallbackToFp16 ? JSON.stringify(draft()) : null) ||
          companionDraft !== (copiesPackedCompanions() ? JSON.stringify(draft()) : null)) {
        schedulePlan();
        return;
      }
      checkPlanPrecision(plan, payload);
      state.plan = plan;
      state.planAudioDraft = audioDraft;
      state.planFp8Draft = fp8Draft;
      state.planCompanionDraft = companionDraft;
      if (payload.roundQ8FallbackToFp16 || payload.roundFp8FallbackToFp16 || payload.exactBf16 || state.audioDetail) renderOptions();
      state.planPrefersTested = payload.preferTestedComfyUi;
      const notes = plan.gpuFit ? [formatBytes(plan.stagingBytes) + " peak staging · " + plan.gpuFit.recipes.length + " candidates",
        ...plan.limitations] : [
        plan.target.label + (payload.nvFp4Search ? " · " + nvFp4Label(plan.nvFp4Search) : "") + " · " + formatBytes(plan.outputBytes),
        plan.preservedTensors.toLocaleString() + " tensors remain at source precision",
        ...plan.limitations
      ];
      if (plan.gpuFit) set("fit-recipes", plan.gpuFit.recipes.map(recipe =>
        formatName(recipe.target) + (recipe.depth === "Thorough" ? " adaptive" : recipe.depth === "Deep" ? " tuned" :
          recipe.target === "Int8ConvRot" ? " reference" : "")).join(" · "));
      if (plan.availableBytes < (plan.stagingBytes ?? plan.outputBytes)) {
        if (!plan.gpuFit || !isPendingExport(payload.exportName)) state.plan = null;
        if (plan.gpuFit && !state.plan) notes.push("Choose a destination with more space.");
      }
      set("plan-summary", notes.join(" · "));
      if (payload.preferTestedComfyUi) {
        set("plan-tested-recipe", testedRecipeNote(plan));
        byId("plan-tested-recipe").hidden = false;
      }
      renderCandidates(plan.candidates);
    } catch (err) {
      if (revision !== planRevision) return;
      set("plan-summary", err.message);
    }
    renderControls();
  }, 200);
}
function setMode(mode) {
  if (!state.source) return;
  state.mode = mode;
  state.exactLimit = false;
  if (mode === "exact" && (!state.format || state.format === "Auto"))
    state.format = state.source.targets.find(t => t.available)?.format ?? null;
  byId("export-name").value = defaultName();
  renderWorkbench();
  schedulePlan();
}
function setBudget(gibValue) {
  byId("budget-value").value = String(gibValue);
  byId("budget").value = byId("budget-value").value;
}
function interpretGoal(command, targets, selected) {
  const result = {};
  const cap = command.match(/(?:under|limit|at most|fit(?: within)?|≤|<)\s*([\d.]+)\s*(gib|mib|gb|mb|bytes?)\b/i);
  if (cap) {
    const factor = { gib, mib: 1024 ** 2, gb: 10 ** 9, mb: 10 ** 6, byte: 1, bytes: 1 }[cap[2].toLowerCase()];
    const bytes = Number(cap[1]) * factor;
    if (!Number.isSafeInteger(Math.round(bytes)) || bytes < 1) throw new Error("Enter a valid file-size limit.");
    result.bytes = Math.round(bytes);
  }
  const alias = [
    [/\bbf16\b/i, "BFloat16"], [/\bfp16\b/i, "Float16"],
    [/\bfp8(?:[ -]+e[45]m[32])?\b/i, match => /e5m2/i.test(match[0]) ? "ScaledFp8E5M2" : "ScaledFp8"],
    [/\b(?:int[48][ -]+convrot|convrot|int8)\b/i, match => ({int8:"Int8"})[match[0].toLowerCase()] ??
      (/^int4/i.test(match[0]) ? "Int4ConvRot" : "Int8ConvRot")],
    [/\bw[3-6]a8\b/i, match => match[0].toUpperCase()], [/\bmxfp8\b/i, "MxFp8"],
    [/\bnvfp4\b/i, "NvFp4"], [/\bmxfp4\b/i, "MxFp4Gguf"], [/\bsvdquant\b/i, "SvdQuantInt4"],
    [/\bnf4\b/i, "Nf4"], [/\b(?:bnb|bitsandbytes)[ -]+fp4\b/i, "BnbFp4"],
    [/\biq(?:4[_-](?:nl|xs)|3[_-]s|2[_-](?:xxs|xs|s))\b/i, match => match[0].toUpperCase().replace("-", "_")],
    [/\bq([2-6])[_-]?k\b/i, match => "Q" + match[1] + "_K"], [/\bq8[_-]?0\b/i, "Q8_0"]
  ];
  for (const [pattern, option] of alias) {
    for (const match of command.matchAll(new RegExp(pattern.source, pattern.flags + "g"))) {
      const target = typeof option === "function" ? option(match) : option;
      const available = targets.find(t => t.format === target && t.available);
      if (!available) throw new Error(formatName(target) + " is unavailable for the selected source.");
      if (result.target && result.target !== target) throw new Error("Name one exact format per export.");
      result.target = target;
    }
  }
  if (/\b(?:keep|preserve|pin)\b.*\b(?:this|selected)\b/i.test(command)) {
    if (!selected) throw new Error("Select a tensor in Find tensors first.");
    result.pin = selected;
  }
  const searches = [["fidelity", "Fidelity"], ["deep", "Deep"], ["quick", "Quick"]]
    .filter(([word]) => new RegExp("\\b" + word + "\\b", "i").test(command));
  if (searches.length > 1) throw new Error("Choose one search mode.");
  if (searches.length === 1) result.depth = searches[0][1];
  if (!Object.keys(result).length) throw new Error("Name an eligible format, enter a limit such as under 12 GiB, or refer to the selected tensor.");
  return result;
}
function applyIntent() {
  const goal = interpretGoal(byId("intent").value.trim(), state.source?.targets ?? [], selectedTensor);
  const original = draft();
  const rename = original.exportName === defaultName();
  intentUndo = { ...original, manualPins: [...state.pins] };
  if (goal.bytes !== undefined) {
    setBudget(goal.bytes / gib);
    state.mode = "budget";
    state.exactLimit = false;
  }
  if (goal.target) {
    state.exactLimit = state.mode === "budget" || state.exactLimit;
    state.mode = "exact";
    state.format = goal.target;
  }
  if (goal.pin) state.pins.add(goal.pin);
  if (goal.depth) byId("depth").value = goal.depth;
  notice("");
  if (rename) byId("export-name").value = defaultName();
  renderWorkbench();
  schedulePlan();
}
function renderCandidates(items) {
  const list = byId("candidate-list");
  list.replaceChildren();
  byId("candidate-scores").hidden = !items?.length;
  if (!items?.length) return;
  list.append(tag("p", `Ranked on the same ${items[0].sharedTensors} sampled tensors.`, "secondary"));
  for (const candidate of items) {
    const action = button(formatName(candidate.format), () => selectFormat(candidate.format), "text-button");
    const row = tag("div", "", "row candidate-option");
    row.append(action, tag("span", `${formatBytes(candidate.outputBytes)} · ${(candidate.relativeRmse * 100).toFixed(3)}% RMS error`));
    list.append(row);
  }
}
function renderTensors() {
  const query = byId("tensor-filter").value.trim();
  const matches = (state.source?.tensors ?? []).filter(t => t.name.toLowerCase().includes(query.toLowerCase()));
  const list = byId("tensor-list");
  list.replaceChildren();
  set("tensor-found", matches.length.toLocaleString() + " matches" + (matches.length > 200 ? " · Showing first 200" : ""));
  byId("pin-prefix").disabled = !query || !matches.some(t => t.name.startsWith(query));
  for (const t of matches.slice(0, 200)) {
    const row = button("", () => {
      selectedTensor = t.name;
      if (state.pins.has(t.name)) state.pins.delete(t.name);
      else state.pins.add(t.name);
      row.setAttribute("aria-pressed", String(state.pins.has(t.name)));
      renderPins();
      schedulePlan();
    }, "tensor");
    row.setAttribute("aria-pressed", String(state.pins.has(t.name)));
    row.append(tag("span", t.name), tag("small", t.dtype + " · " + formatBytes(t.bytes), "secondary"));
    list.append(row);
  }
}
function renderProgress(progress) {
  byId("progress-strip").hidden = false;
  byId("progress-pause").hidden = !state.running;
  if (Number.isFinite(progress.fraction)) byId("progress").value = progress.fraction;
  else byId("progress").removeAttribute("value");
  set("progress-title", progress.phase);
  set("progress-detail", progress.tensor ? progress.message + " · " + progress.tensor : progress.message);
}
async function run() {
  if (state.running || !state.plan || byId("run").disabled) return;
  const payload = draft();
  if (state.planAudioDraft !== (usingAudioDetail() ? JSON.stringify(payload) : null) ||
      state.planFp8Draft !== (payload.roundFp8FallbackToFp16 ? JSON.stringify(payload) : null) ||
      state.planCompanionDraft !== (copiesPackedCompanions() ? JSON.stringify(payload) : null) ||
      !confirmsCompanionPlan(state.plan, payload) ||
      !confirmsFp8Plan(state.plan, payload) ||
      (usingAudioDetail() && !confirmsAudioPlan(state.plan, payload)) ||
      state.planPrefersTested !== payload.preferTestedComfyUi ||
      (state.plan.nvFp4Search ?? "Standard") !== (payload.nvFp4Search ?? "Standard") ||
      !!state.plan.exactBf16 !== !!payload.exactBf16 ||
      !!state.plan.roundQ8FallbackToFp16 !== !!payload.roundQ8FallbackToFp16) {
    schedulePlan();
    return;
  }
  const resume = isPendingExport(payload.exportName);
  notice("");
  state.pendingJob = { source: state.source.path, destination: exportPath(payload.exportName),
    nvFp4Search: payload.nvFp4Search,
    roundQ8FallbackToFp16: payload.roundQ8FallbackToFp16,
    roundFp8FallbackToFp16: payload.roundFp8FallbackToFp16,
    exactBf16: payload.exactBf16,
    preserve: payload.preserve, bFloat16Vae: payload.bFloat16Vae,
    guardVaeRounding: payload.guardVaeRounding, adaptiveVae: payload.adaptiveVae,
    preferTestedComfyUi: payload.preferTestedComfyUi };
  state.running = true;
  renderControls();
  renderProgress({ phase: "Starting", message: "Opening source files" });
  try {
    const result = await rpc(resume ? "resume" : "run", payload);
    state.history.unshift(result);
    state.pendingJob = null;
    state.roundQ8FallbackToFp16 = false;
    state.roundFp8FallbackToFp16 = false;
    activeId = result.id;
    renderHistory();
    view("results");
  } catch (err) {
    notice(err.message);
    set("progress-title", "Paused or stopped");
    set("progress-detail", err.message);
  } finally {
    state.running = false;
    byId("progress-pause").hidden = true;
    if (!state.pendingJob && (payload.roundQ8FallbackToFp16 || payload.roundFp8FallbackToFp16)) schedulePlan();
    else renderControls();
  }
}
function resultMetric(parent, noun, value) {
  const entry = tag("div");
  entry.append(tag("dt", noun), tag("dd", value));
  parent.append(entry);
}
async function loadWindowsInfo() {
  const info = await rpc("windowsInfo");
  const m = info.machine;
  const p = m.processor;
  byId("explorer-integration").checked = info.explorer;
  byId("windows-notifications").checked = info.notifications;
  set("server-path", info.server);
  const facts = byId("machine-readings");
  facts.replaceChildren();
  resultMetric(facts, "Processor", p.name);
  const topology = [`${p.availableLogicalProcessors} available threads`];
  if (p.physicalCores !== null) topology.push(`${p.physicalCores} physical cores`);
  if (p.sockets !== null) topology.push(`${p.sockets} CPU socket${p.sockets === 1 ? "" : "s"}`);
  if (p.processorGroups > 1) topology.push(`${p.processorGroups} processor groups`);
  resultMetric(facts, "Topology", topology.join(" · "));
  resultMetric(facts, "Available RAM", `${formatBytes(m.availableMemoryBytes)} / ${formatBytes(m.physicalMemoryBytes)}`);
  resultMetric(facts, "Power", [m.power, m.batteryPercent === null ? null : `${m.batteryPercent}%`].filter(Boolean).join(" · "));
  for (const volume of m.volumes) resultMetric(facts, volume.root + " available", formatBytes(volume.availableBytes));
  const devices = byId("machine-devices");
  devices.replaceChildren();
  for (const g of m.graphics) devices.append(tag("p", `${g.name} · ${formatBytes(g.dedicatedBytes)} dedicated` +
    (g.integrated ? " · Integrated GPU" : "") + (g.cudaCasts ? " · CUDA casts available" : "") +
    (g.vulkanCasts ? " · Vulkan casts available" : "")));
  if (!m.graphics.length) devices.append(tag("p", "No display adapter was identified.", "secondary"));
}
function recordedAudio(review) {
  // The host matches the exact source and output. Never guess a study from a name or clip count.
  const audio = review?.audio;
  if (review?.evaluation !== "audio" || review.status !== "task-specific-evaluation" || !audio) return null;
  const { tested, identical, withinLimits, worstLatent, worstSpectrum, worstWaveform, worstDecoderSpectrum } = audio;
  const error = value => Number.isFinite(value) && value >= 0;
  if (typeof audio.studySha256 !== "string" || !/^[a-f0-9]{64}$/i.test(audio.studySha256) ||
      ![tested, identical, withinLimits].every(Number.isSafeInteger) ||
      tested < 1 || identical < 0 || identical > withinLimits || withinLimits > tested ||
      ![worstLatent, worstSpectrum, worstWaveform].every(error) ||
      (worstDecoderSpectrum != null && !error(worstDecoderSpectrum))) return null;
  return audio;
}

function imageReviewText(review) {
  if (!review) return "No recorded image comparison.";
  if (review.evaluation === "language") return "Check text and vision tasks separately. Image scores cannot assess generated text.";
  if (review.evaluation === "audio") {
    const audio = recordedAudio(review);
    if (!audio) return "No recorded audio comparison matches this source and export. Listen to both before choosing.";
    const { studyLabel, tested, identical, withinLimits } = audio;
    const name = typeof studyLabel === "string" && studyLabel ? studyLabel + " · " : "";
    return `${name}${withinLimits} of ${tested} audio checks met the error limits. ${identical} matched exactly. ` +
      "These measurements cannot tell you how it sounds. Listen to both versions before choosing.";
  }
  if (review.status === "task-specific-evaluation") return "Quality needs a test suited to this model’s task.";
  const frames = review.evaluation === "video-frame";
  if (!review.tested) return frames ? "No matching frame comparisons. Motion and audio need separate checks." :
    "No image comparisons on record for this exact source and export.";
  const count = review.tested;
  const unit = frames ? "sampled frames" : review.evaluation === "component" ? "component tests" : "images";
  const detail = `${review.identical} of ${count} ${unit} matched exactly.`;
  if (frames) return `Frame review needed. ${detail} Motion and audio need separate checks.`;
  return (review.status === "passed-tested-cases" ? "Tested cases passed. " : "Image review needed. ") + detail;
}

function addImageReview(proof, remaining, review, label) {
  const line = tag("p");
  line.append(tag("strong", label + " "), tag("span", imageReviewText(review)));
  proof.append(line);
  const score = value => value === 0 ? "0" : value.toPrecision(4);
  if (review?.evaluation === "audio") {
    const audio = recordedAudio(review);
    if (!audio) return;
    const { worstLatent, worstSpectrum, worstDecoderSpectrum, worstWaveform } = audio;
    const errors = ["Largest relative errors", "Latent " + score(worstLatent), "Spectrum " + score(worstSpectrum)];
    if (worstDecoderSpectrum != null) errors.push("Decoder-only spectrum " + score(worstDecoderSpectrum));
    errors.push("Waveform " + score(worstWaveform));
    remaining.append(tag("li", errors.join(" · ")),
      tag("li", "Lower errors mean a closer match. Waveform error is shown for context only."),
      tag("li", "Audio study SHA-256 · " + audio.studySha256));
    return;
  }
  if (review?.worst) {
    const { lpips, flipP99, dreamsim } = review.worst;
    remaining.append(tag("li", `${label} Highest distances across these tests · LPIPS ${score(lpips)} · FLIP P99 ${score(flipP99)} · DreamSim ${score(dreamsim)}`));
  }
}

function renderHistory() {
  set("result-count", state.history.length || "");
  const list = byId("history");
  list.replaceChildren();
  if (!activeId || !state.history.some(j => j.id === activeId)) activeId = state.history[0]?.id;
  for (const item of state.history.slice(0, 100)) {
    const row = button("", () => { activeId = item.id; renderHistory(); }, "history-item");
    row.setAttribute("aria-pressed", String(activeId === item.id));
    row.append(tag("strong", pathName(item.request.destination)),
      tag("small", formatName(item.report.target) + " · " + formatBytes(item.report.outputBytes), "secondary"));
    list.append(row);
  }
  const detail = byId("result-detail");
  detail.replaceChildren();
  const item = state.history.find(j => j.id === activeId);
  if (!item) {
    detail.append(tag("h2", "No exports yet"), tag("p", "Completed conversions and their evidence appear here.", "secondary"));
    return;
  }
  const r = item.report;
  const language = r.kind === "LanguageModel";
  const actions = tag("div", "", "actions");
  actions.append(button("Show in Explorer", () => rpc("showExport", { id: item.id })),
    button("Verify SHA-256", async () => { await rpc("verify", { id: item.id }); set("audit-state", "SHA-256 matches the export report."); }),
    button("Branch recipe", async () => { applyWorkspace(await rpc("branch", { id: item.id })); view("workbench"); }));
  if (state.comfyCoverageAvailable && r.artifactFile === "model.safetensors" &&
      ["Checkpoint", "DiffusionModel"].includes(r.kind)) {
    const verifyLoad = button("Check load in ComfyUI", async () => {
      const checked = await checkComfyLoad({ id: item.id });
      const current = state.history.findIndex(entry => entry.id === item.id);
      if (checked && current >= 0) state.history[current] = { ...state.history[current], comfyLoad: checked };
      renderHistory();
    });
    verifyLoad.disabled = state.running;
    actions.append(verifyLoad);
  }
  if (item.runtimeComparable) {
    const compare = button(language ? "Check text generation" : "Compare in runtime", async () => {
      if (state.running) return;
      state.running = true;
      renderControls();
      compare.disabled = true;
      try {
        const evaluated = await rpc("verifyRuntime", { id: item.id });
        if (evaluated) state.history[state.history.indexOf(item)] = evaluated;
      } finally {
        state.running = false;
        byId("progress-pause").hidden = true;
        renderControls();
        renderHistory();
      }
    });
    actions.append(compare);
  }
  const metrics = tag("dl", "", "result-metrics");
  const saving = 100 * (1 - r.outputBytes / r.sourceBytes);
  resultMetric(metrics, "File size", formatBytes(r.outputBytes));
  resultMetric(metrics, "Smaller on disk", saving.toFixed(1) + "%");
  resultMetric(metrics, "Elapsed time", duration(r.wallSeconds));
  const proof = tag("div", "", "proof");
  const comparison = r.runtimeEvidence;
  proof.append(tag("strong", r.runtimeVerified ? (language ? "Text generation passed" : "Runtime comparison passed") : comparison ?
    "Runtime comparison exceeded a fidelity threshold" : "Format checked · Runtime comparison pending"),
    tag("p", typeof comparison?.workload === "string" ? comparison.workload :
      runtimeDimensions(comparison) ?? r.pendingChecks[0] ?? r.runtime));
  if (r.selectionEvidence) proof.append(tag("p", r.selectionEvidence.decision));
  if (r.usedTestedRecipe) proof.append(tag("p",
    "File size used a recipe previously tested with this file in ComfyUI. Check how it looks in your workflow."));
  else if (r.preferTestedComfyUi) proof.append(tag("p",
    "No tested ComfyUI recipe matched this file and limit. TensorLathe selected by weight error."));
  if (r.bFloat16Vae) proof.append(tag("p", "FP16 checkpoint with an experimental BF16 VAE."));
  if (r.exactBf16) proof.append(tag("p", "Exact BF16 storage preserved every converted weight value. Check the result in your app."));
  if (nvFp4Label(r.nvFp4Search)) proof.append(tag("p", "NVFP4 " + nvFp4Label(r.nvFp4Search) + " (experimental)."));
  if (r.roundQ8FallbackToFp16) {
    const count = r.roundedQ8FallbackCasts;
    const rounded = Number.isSafeInteger(count) && count > 0
      ? count.toLocaleString() + (count === 1 ? " tensor" : " tensors") : "weights";
    proof.append(tag("p", "Smaller file rounded " + rounded + " outside Q8_0 from FP32 to FP16. Image details may change."));
  }
  if (r.roundFp8FallbackToFp16 || item.request?.roundFp8FallbackToFp16) {
    const count = r.roundedFp8FallbackCasts;
    const confirmed = r.roundFp8FallbackToFp16 === true && item.request?.roundFp8FallbackToFp16 === true &&
      r.target === "ScaledFp8" && Number.isSafeInteger(count) && count > 0;
    proof.append(tag("p", confirmed ?
      "FP8 Compact rounded " + count.toLocaleString() + (count === 1 ? " tensor" : " tensors") +
      " outside FP8 from FP32 to FP16. Pinned weights kept their precision. Image details may change." :
      "The report does not confirm the FP8 Compact settings. Verify the export before using it."));
  }
  if (r.guardVaeRounding || r.adaptiveVae) {
    const records = (r.weightEvidence ?? []).filter(t => t.bf16RoundTrip).map(t => t.bf16RoundTrip);
    const changed = records.reduce((sum, t) => sum + t.adjusted, 0);
    const gaps = records.reduce((sum, t) => sum + t.unreachable, 0);
    const fallback = (r.weightEvidence ?? []).filter(t => t.encoding === "BF16").length;
    proof.append(tag("p", r.adaptiveVae
      ? `Adaptive VAE used BF16 for ${fallback.toLocaleString()} tensors and guarded FP16 for ${records.length.toLocaleString()}. Check the output in your app.`
      : `Guarded FP16 adjusted ${changed.toLocaleString()} weights for BF16 playback. ${gaps.toLocaleString()} values had no matching FP16 code.`));
  }
  if (item.comfyLoad) proof.append(tag("p", comfyLoadSummary(item.comfyLoad)));
  if (r.gpuFit) proof.append(tag("p", `${formatBytes(r.gpuFit.workload.maximumVramBytes)} GPU budget · ${r.gpuFit.workload.width} × ${r.gpuFit.workload.height}`));
  if (r.fullPrecisionMatmul?.length) {
    const scope = r.fullPrecisionMatmul.includes("*") ? "All packed linears" : `${r.fullPrecisionMatmul.length} packed linears`;
    proof.append(tag("p", scope + " use floating-point matrix multiplication"));
  }
  const proofLinks = tag("details");
  proofLinks.append(tag("summary", "Verification details"));
  const remaining = tag("ul");
  addImageReview(proof, remaining, r.perceptual, "Recorded quality checks");
  if (r.perceptual && r.perceptual.evaluation !== "audio" && r.perceptual.status !== "task-specific-evaluation") {
    const load = button("Check saved image scores", async () => {
      if (state.running) return;
      state.running = true;
      load.disabled = true;
      renderControls();
      try {
        const result = await rpc("verifyPerceptual", { id: item.id });
        if (result) {
          const cases = result.cases;
          const max = key => Math.max(...cases.map(row => row.scores[key]));
          item.importedReview = { status: result.status, evaluation: result.evaluation, tested: cases.length,
            identical: cases.filter(row => row.status === "recorded-pixel-identical").length,
            receipt: result.receiptSha256, worst: cases.length ? { lpips: max("lpips"), flipP99: max("flipP99"), dreamsim: max("dreamsim") } : null };
        }
      } finally {
        state.running = false;
        renderControls();
        renderHistory();
      }
    });
    load.disabled = state.running;
    load.title = "Choose a trusted comparison JSON. TensorLathe checks the export and reads the saved scores without generating images.";
    actions.append(load);
  }
  if (item.importedReview) {
    addImageReview(proof, remaining, item.importedReview, "Imported scores");
    remaining.append(tag("li", "Imported score file SHA-256 · " + item.importedReview.receipt));
  }
  for (const check of r.pendingChecks) remaining.append(tag("li", check));
  remaining.append(tag("li", "Destination runtime · " + r.runtime), tag("li", "Execution · " + r.device),
    tag("li", "Peak process memory · " + formatBytes(r.peakWorkingSetBytes)), tag("li", "SHA-256 · " + r.artifactSha256));
  if (language && comparison) {
    if (Number.isFinite(comparison.sourcePerplexity)) {
      remaining.append(tag("li", `Source perplexity ${comparison.sourcePerplexity.toFixed(3)}`));
      for (const trial of comparison.trials ?? []) {
        if (Number.isFinite(trial.perplexity)) remaining.append(tag("li",
          `${trial.recipe === comparison.selected ? "Selected " : ""}${trial.recipe} · perplexity ${trial.perplexity.toFixed(3)} · ${formatBytes(trial.bytes)}`));
      }
    }
  } else if (comparison) {
    remaining.append(tag("li", `${comparison.runtime} · torch ${comparison.torch} · ${comparison.device.toUpperCase()}`));
    for (const [i, item] of (comparison.cases ?? []).entries()) {
      if (Number.isFinite(item.relative_rmse))
        remaining.append(tag("li", `Case ${i + 1} · ${(item.relative_rmse * 100).toFixed(3)}% relative RMS error`));
      const measures = [];
      for (const [key, label] of [["first_denoised", "First prediction"], ["middle_denoised", "Middle prediction"],
        ["final_latent", "Final latent"], ["image", "Decoded output"], ["frame_delta", "Frame-to-frame change"]]) {
        const error = item[key]?.relative_rmse;
        const limit = comparison.gates?.[key + "_relative_rmse"];
        if (Number.isFinite(error))
          measures.push(`${label} ${(error * 100).toFixed(1)}%${error > limit ? ` (${(limit * 100).toFixed(0)}% limit)` : ""}`);
      }
      if (measures.length) remaining.append(tag("li", `Seed ${item.seed} · RMS error · ${measures.join(" · ")}`));
    }
  }
  proofLinks.append(remaining);
  const auditState = tag("p", "", "secondary");
  auditState.id = "audit-state";
  detail.append(tag("h2", pathName(item.request.destination)), actions, metrics, proof);
  if (comparison?.performance || comparison?.isolated_arms) detail.append(runtimePerformance(comparison));
  if (r.gpuFit) detail.append(gpuFitComparison(r.gpuFit));
  if (r.nativeTimings) {
    const timings = r.nativeTimings;
    const phases = tag("details");
    phases.append(tag("summary", timings.resumedFromCheckpoint ? "Conversion timing since resume" : "Conversion timing"));
    const breakdown = tag("dl", "", "result-metrics");
    resultMetric(breakdown, "Read layout and plan", duration(timings.planningSeconds));
    if (timings.sourceHashSeconds != null) resultMetric(breakdown, "Read and hash source", duration(timings.sourceHashSeconds));
    resultMetric(breakdown, "Encode and save checkpoints", duration(timings.encodeAndCheckpointSeconds));
    resultMetric(breakdown, "Verify and copy companions", duration(timings.verifyAndCopyCompanionsSeconds));
    phases.append(breakdown);
    detail.append(phases);
  }
  detail.append(proofLinks, auditState);
  if (r.weightEvidence?.length) {
    const castEvidence = r.weightEvidence.filter(item => typeof item.castExact === "boolean");
    if (castEvidence.length === r.weightEvidence.length && ["Float16", "BFloat16"].includes(r.target)) {
      const rounded = castEvidence.filter(item => !item.castExact).length;
      const message = rounded === 0
        ? "Every converted weight value matched the original exactly."
        : `Rounding changed values in ${rounded.toLocaleString()} of ${castEvidence.length.toLocaleString()} converted tensors.`;
      detail.append(tag("p", "Recorded during conversion. " + message + " Image and sound quality are checked separately."));
    }
    detail.append(tag("h3", r.activationCalibrationSha256 ? "Measured recipe error" : "Measured weight error"));
    const figure = tag("div", "", "quality-rows");
    const largest = [...r.weightEvidence].sort((a, b) => b.relativeRmse - a.relativeRmse).slice(0, 8);
    const maximum = Math.max(0.00001, ...largest.map(v => Math.max(v.relativeRmse, v.baselineRelativeRmse)));
    for (const entry of largest) {
      const row = tag("div", "", "quality-row");
      const meter = tag("meter", "", "fidelity-meter");
      meter.max = maximum;
      meter.value = entry.relativeRmse;
      meter.setAttribute("aria-label", entry.tensor + " sampled relative RMS error");
      const score = (entry.relativeRmse * 100).toFixed(3) + "%";
      const baseline = (entry.baselineRelativeRmse * 100).toFixed(3) + "%";
      row.title = entry.recipe + " · " + entry.samples.toLocaleString() + " measured values";
      row.append(tag("code", entry.tensor), meter, tag("small", score + " / " + baseline, "secondary"));
      figure.append(row);
    }
    detail.append(tag("p", "Sampled relative RMS error for selected and reference weights. A zero sample can miss changes elsewhere.", "secondary"), figure);
  }
}
function runtimeDimensions(comparison) {
  const spec = typeof comparison?.workload === "object" ? comparison.workload : comparison;
  if (!spec?.width || !spec.height || !spec.steps) return null;
  const frames = spec.frames > 1 ? ` · ${spec.frames} frames` : "";
  return `${spec.width} × ${spec.height}${frames} · ${spec.steps} steps`;
}
function runtimePerformance(comparison) {
  const { source, export: exported } = comparison.performance ?? comparison.isolated_arms;
  const table = tag("table", "", "runtime-performance");
  const fit = comparison.gpu_fit;
  const title = fit ? "Image generation" : Number.isFinite(source.seconds) ? "Runtime comparison" : "Denoising";
  table.append(tag("caption", [title, runtimeDimensions(comparison)].filter(Boolean).join(" · ")));
  const header = tag("thead");
  const columns = tag("tr");
  for (const title of ["Measurement", "Source", "Export"]) columns.append(tag("th", title));
  header.append(columns);
  const body = tag("tbody");
  const seconds = value => `${value.toFixed(2)} s`;
  if (fit) {
    add("Time to first image", seconds(fit.source.cold.seconds), seconds(fit.export.cold.seconds));
    add("Warm image time", seconds(fit.source.median_warm_seconds), seconds(fit.export.median_warm_seconds));
    add("Peak GPU memory", formatBytes(fit.source.peak_device_bytes), formatBytes(fit.export.peak_device_bytes));
    add("Offloaded denoiser weights", formatBytes(fit.source.denoiser_offloaded_bytes), formatBytes(fit.export.denoiser_offloaded_bytes));
  } else {
    if (Number.isFinite(source.seconds) && Number.isFinite(exported.seconds))
      add("Load, denoise and decode", seconds(source.seconds), seconds(exported.seconds));
    if (Number.isFinite(source.median_denoise_seconds) && Number.isFinite(exported.median_denoise_seconds))
      add("Median denoise time", seconds(source.median_denoise_seconds), seconds(exported.median_denoise_seconds));
    addMemory("Sampled peak GPU memory", source.sampled_device_used_bytes, exported.sampled_device_used_bytes);
    addMemory("Peak GPU allocation", source.max_denoise_peak_allocated_bytes ?? source.peak_allocated_bytes,
      exported.max_denoise_peak_allocated_bytes ?? exported.peak_allocated_bytes);
    addMemory("Peak GPU allocator reservation", source.peak_reserved_bytes, exported.peak_reserved_bytes);
    addMemory("GPU headroom", source.reserve_gpu_bytes, exported.reserve_gpu_bytes);
  }
  table.append(header, body);
  return table;

  function addMemory(name, baseline, output) {
    if (baseline > 0 && output > 0) add(name, formatBytes(baseline), formatBytes(output));
  }
  function add(name, baseline, output) {
    const row = tag("tr");
    const heading = tag("th", name);
    heading.scope = "row";
    row.append(heading, tag("td", baseline), tag("td", output));
    body.append(row);
  }
}
function gpuFitComparison(fit) {
  const details = tag("details");
  details.append(tag("summary", "GPU benchmark candidates"));
  if (fit.lowestVramRecipe || fit.highestFidelityRecipe) {
    const leaders = tag("dl", "", "result-metrics");
    resultMetric(leaders, "Fastest qualifying", fit.selectedRecipe);
    if (fit.lowestVramRecipe) resultMetric(leaders, "Lowest measured VRAM", fit.lowestVramRecipe);
    if (fit.highestFidelityRecipe) resultMetric(leaders, "Closest to source", fit.highestFidelityRecipe);
    details.append(leaders);
  }
  const list = tag("ul");
  for (const candidate of fit.trials) {
    const status = candidate.recipe === fit.selectedRecipe ? "Selected" : candidate.equivalentMeasuredRecipe ?
      `Identical weights to ${candidate.equivalentMeasuredRecipe}` : candidate.detail ??
      (candidate.peakDeviceBytes > fit.workload.maximumVramBytes ? "Over GPU budget" : "Qualified");
    const measured = candidate.warmImageSeconds == null ? "" :
      ` · ${duration(candidate.warmImageSeconds)} warm · ${formatBytes(candidate.peakDeviceBytes)} peak`;
    list.append(tag("li", `${candidate.recipe} · ${status}${measured}`));
  }
  details.append(list);
  return details;
}
function renderRecipes() {
  const library = byId("recipe-library");
  library.replaceChildren();
  if (!state.recipes.length) library.append(tag("p", "Save a configured conversion to reuse it with another model.", "secondary"));
  for (const item of state.recipes) {
    const card = tag("article", "", "panel recipe-tile");
    card.append(tag("h2", item.name), tag("span", "Version " + item.version + " · " +
      (item.draft.gpuFit ? "Fit my GPU" : formatName(item.draft.target)), "secondary"));
    if (audioRecipe(item.draft.preserve) || aceAudioRecipe(item.draft)) card.append(tag("small", "Preserve audio detail"));
    else if (item.draft.preserve.length) card.append(tag("small", item.draft.preserve.length + " precision locks"));
    if (item.draft.preferTestedComfyUi) card.append(tag("small", "Prefer a tested ComfyUI recipe when available"));
    if (item.draft.bFloat16Vae) card.append(tag("small", "Experimental BF16 VAE"));
    if (item.draft.exactBf16) card.append(tag("small", "Only convert without rounding"));
    if (nvFp4Label(item.draft.nvFp4Search)) card.append(tag("small", nvFp4Label(item.draft.nvFp4Search) + " (experimental)"));
    if (item.draft.roundQ8FallbackToFp16) card.append(tag("small", "Smaller file · FP16 for weights outside Q8_0"));
    if (item.draft.roundFp8FallbackToFp16) card.append(tag("small", "FP8 Compact rounds unpinned weights and biases to FP16 outside FP8"));
    if (item.draft.adaptiveVae || item.draft.guardVaeRounding)
      card.append(tag("small", item.draft.adaptiveVae ? "Adaptive VAE" : "Guarded FP16 VAE"));
    const row = tag("div", "", "actions");
    row.append(button("Use recipe", () => useRecipe(item.draft)),
      button("Remove", async () => { state.recipes = await rpc("removeRecipe", { id: item.id }); renderRecipes(); }, "text-button"));
    card.append(row);
    library.append(card);
  }
}
function useRecipe(recipe) {
  checkFp8Recipe(recipe);
  if (!state.source) { view("workbench"); throw new Error("Open a model before applying a recipe."); }
  checkNvFp4Recipe(recipe);
  if (aceAudioRecipe(recipe) && (state.sourceChanged || state.source.architecture !== "ace1.5" ||
      state.audioLocks.length !== aceDetailNames.length))
    throw new Error("These audio precision locks need the original BF16 ACE-Step 1.5 XL layout.");
  if (audioRecipe(recipe.preserve) && (!state.audioLocks.length || !state.audioLocks.every(k => recipe.preserve.includes(k)) ||
      !["Float16", "BFloat16"].includes(recipe.target) || recipe.exactBf16 || recipe.gpuFit ||
      recipe.depth === "Fidelity" || recipe.requantize || vaeMode(recipe) !== "standard"))
    throw new Error("Preserve audio detail needs the original FP32 MiniMax H3 audio VAE and standard FP16 or BF16 rounding.");
  if (recipe.exactBf16 && (!supportsExactBf16() || recipe.target !== "BFloat16" || recipe.gpuFit ||
      recipe.requantize || recipe.languageCalibration || !["Quick", "Deep", "Thorough"].includes(recipe.depth)))
    throw new Error("This recipe needs original FP32 weights and manual BF16 storage without rounding.");
  if (recipe.roundQ8FallbackToFp16 && (!supportsQ8Fallback() || recipe.target !== "Q8_0" || recipe.gpuFit ||
      recipe.requantize || recipe.languageCalibration || !allowsQ8Fallback(recipe.depth, recipe.device)))
    throw new Error("Smaller file needs a compatible FP32 diffusion model and direct Q8_0 conversion with Automatic or CPU.");
  if (vaeMode(recipe) !== "standard" && (recipe.target !== "Float16" || recipe.gpuFit ||
      recipe.depth === "Fidelity" || !supportsVaeRounding(recipe.preserve ?? []) || recipe.bFloat16Vae ||
      (recipe.adaptiveVae && recipe.guardVaeRounding)))
    throw new Error("This recipe needs an unpinned FP32 VAE and one manual FP16 rounding option.");
  if (recipe.target !== "Auto" && !state.source.targets.some(t => t.available && t.format === recipe.target))
    throw new Error("The saved recipe's format is unavailable for this source.");
  if (recipe.bFloat16Vae && (recipe.target !== "Float16" || recipe.gpuFit || recipe.depth === "Fidelity" ||
      !supportsBf16Vae(recipe.preserve ?? []) || overlapsVae(recipe.preserve ?? [])))
    throw new Error("This recipe requires a compatible FP16 checkpoint with an unpinned FP32 VAE.");
  restoreRequest({ ...recipe, destination: defaultName(), allowRequantization: false }, false);
  byId("export-name").value = defaultName();
  view("workbench");
  renderWorkbench();
  schedulePlan();
}
function bind(id, action) {
  byId(id).addEventListener("click", async event => {
    try { await action(event); } catch (err) { notice(err.message); }
  });
}
async function openModel(action = "openModel") {
  notice("");
  applyWorkspace(await rpc(action));
  view("workbench");
}
bind("open", () => openModel());
bind("empty-open", () => openModel());
bind("open-folder", () => openModel("openModelFolder"));

// This exporter uses two files and one reviewed request. Keep the current
// single-file conversion and any resumable job intact while the dialog is open.
const tiny = { choices: {}, review: null, result: null, busy: false };
const tinyRoles = ["encoder", "decoder", "parent"];
const tinyFamily = () => byId("tiny-family").value || null;
const tinyName = () => byId("tiny-name").value.trim();
function tinyStatus(text = "", kind = "") {
  set("tiny-status", text);
  byId("tiny-status").dataset.kind = kind;
}
function tinyProgress(update) {
  const meter = byId("tiny-meter");
  if (Number.isFinite(update.fraction)) meter.value = update.fraction;
  else meter.removeAttribute("value");
  tinyStatus([update.phase, update.message].filter(Boolean).join(" · "));
}
function tinyControls() {
  const { busy, review, result } = tiny;
  const ready = tinyRoles.every(role => tiny.choices[role]) && tinyName().length > 0;
  byId("tiny-setup").hidden = !!result;
  byId("tiny-summary").hidden = !(result || review);
  byId("tiny-plan").hidden = !!(result || review);
  byId("tiny-plan").disabled = busy || !ready;
  byId("tiny-run").hidden = !review || !!result;
  for (const id of ["reset", "verify", "reveal"]) byId("tiny-" + id).hidden = !result;
  for (const id of [...tinyRoles, "family", "name", "close", "run", "reset", "verify", "reveal"])
    byId("tiny-" + id).disabled = busy;
}
function tinyInvalidate() {
  tiny.review = null;
  tinyStatus();
  tinyControls();
}
function tinyReset() {
  tiny.choices = {};
  tiny.result = null;
  byId("tiny-name").value = "tiny-vae-pair";
  byId("tiny-family").value = "";
  for (const role of tinyRoles) {
    const path = byId("tiny-" + role + "-path");
    path.textContent = path.dataset.initial;
  }
  tinyInvalidate();
}
async function tinyAction(message, action) {
  if (tiny.busy || state.running) return;
  tiny.busy = true;
  byId("tiny-cancel").disabled = false;
  byId("tiny-progress").hidden = !message;
  if (message) tinyProgress({ phase: message });
  tinyControls();
  try { await action(); }
  catch (error) { tinyStatus(error.message, "error"); }
  finally {
    tiny.busy = false;
    byId("tiny-progress").hidden = true;
    tinyControls();
  }
}
function tinyDraft() {
  return { ...tiny.choices, name: tinyName(), family: tinyFamily() };
}
function tinySummary(info, sourceBytes) {
  const size = info.outputBytes ?? info.estimatedBytes;
  set("tiny-files-title", info.family.toUpperCase() + " · " + formatBytes(sourceBytes) +
    (info.outputBytes ? " to " : " to about ") + formatBytes(size));
  set("tiny-folder", info.destination);
  set("tiny-files", info.encoderFile + " + " + info.decoderFile);
}
bind("open-tiny", () => {
  if (state.running || tiny.busy) return;
  tinyControls();
  byId("tiny-dialog").showModal();
  byId(tiny.result ? "tiny-reveal" : "tiny-encoder").focus();
});
byId("tiny-dialog").addEventListener("cancel", event => {
  if (tiny.busy) event.preventDefault();
});
byId("tiny-dialog").addEventListener("close", () => {
  if (tiny.result) return;
  tinyReset();
  rpc("dismissTinyVae").catch(err => notice(err.message));
});
bind("tiny-close", () => { if (!tiny.busy) byId("tiny-dialog").close(); });
bind("tiny-reset", () => { tinyReset(); byId("tiny-encoder").focus(); });
for (const role of tinyRoles) {
  const display = byId("tiny-" + role + "-path");
  display.dataset.initial = display.textContent;
  bind("tiny-" + role, () => tinyAction("", async () => {
    const chosen = await rpc("chooseTinyVae", { role });
    if (!chosen) return;
    tiny.choices[role] = chosen.id;
    display.textContent = chosen.path;
    tinyInvalidate();
  }));
}
byId("tiny-name").addEventListener("input", tinyInvalidate);
byId("tiny-family").addEventListener("change", tinyInvalidate);
bind("tiny-plan", () => tinyAction("Checking both originals…", async () => {
  const draft = tinyDraft();
  const plan = await rpc("planTinyVae", draft);
  if (JSON.stringify(draft) !== JSON.stringify(tinyDraft())) return tinyInvalidate();
  if (!plan.id || !plan.family || (draft.family && plan.family !== draft.family) ||
      (!draft.family && !plan.knownPair) || !plan.encoderFile || !plan.decoderFile)
    throw new Error("Check both original files and their model family again.");
  tinySummary(plan, plan.sourceBytes);
  set("tiny-precision", "TensorLathe will create this folder and keep the originals unchanged.");
  tiny.review = { draft, plan };
  tinyStatus(plan.knownPair ? "Recognized pair. Keep the two exported files together." :
    "The shapes fit this family. Confirm both files came from the same model before converting.",
    plan.knownPair ? "" : "check");
}).then(() => { if (tiny.review) byId("tiny-run").focus(); }));
bind("tiny-run", () => {
  const review = tiny.review;
  if (!review || tiny.busy) return;
  if (JSON.stringify(tinyDraft()) !== JSON.stringify(review.draft)) return tinyInvalidate();
  return tinyAction("Converting both files…", async () => {
    const plan = review.plan;
    tiny.review = null;
    const result = await rpc("runTinyVae", { id: plan.id });
    if (!result.id || result.family !== plan.family || result.destination !== plan.destination ||
        result.encoderFile !== plan.encoderFile || result.decoderFile !== plan.decoderFile ||
        !(result.outputBytes > 0) || !(result.elements > 0) ||
        !(result.bf16Elements >= 0 && result.bf16Elements <= result.elements))
      throw new Error("Could not confirm both outputs. Check the selected folder.");
    tiny.result = result;
    tinySummary(result, plan.sourceBytes);
    const share = (100 * result.bf16Elements / result.elements).toLocaleString(undefined, { maximumFractionDigits: 2 });
    set("tiny-precision", share + "% of weights use BF16. The rest use FP16. Keep these files together.");
    tinyStatus("Pair exported. " + (result.measuredPair && result.evidence ?
      result.evidence : "Image quality has not been measured for these files."));
  }).then(() => byId(tiny.result ? "tiny-reveal" : "tiny-plan").focus());
});
bind("tiny-verify", () => tinyAction("Checking both files…", async () => {
  if (await rpc("verifyTinyVae", { id: tiny.result.id }) !== true)
    throw new Error("Could not confirm the pair. Check the export folder.");
  tinyStatus("Both files match the conversion report.");
}));
bind("tiny-reveal", () => tinyAction("", () => rpc("revealTinyVae", { id: tiny.result.id })));
bind("tiny-cancel", async () => {
  if (!tiny.busy) return;
  byId("tiny-cancel").disabled = true;
  tinyStatus("Canceling…");
  try { await rpc("cancelTinyVae"); }
  catch (err) { tinyStatus(err.message, "error"); }
});
bind("open-online", () => { byId("download-dialog").showModal(); byId("model-link").focus(); });
bind("close-download", () => byId("download-dialog").close());
bind("resume-download", () => acquireModel("resumeDownload"));
bind("merge-shards", () => acquireModel("mergeShards"));
bind("choose-comfy-profile", async () => { applyWorkspace(await rpc("chooseComfyProfile")); });
bind("verify-source-comfy", async () => {
  const path = state.source.path;
  const display = byId("source-comfy-load");
  display.hidden = false;
  display.textContent = "Checking the local loader.";
  try {
    const checked = await checkComfyLoad({});
    if (checked && path === state.source?.path && !state.sourceChanged) display.textContent = comfyLoadSummary(checked);
  } catch (error) {
    if (path === state.source?.path) display.textContent = error.message;
  }
});

function comfyLoadSummary(proof) {
  const result = `Loaded ${proof.model} in ComfyUI ${proof.comfyVersion}`;
  return proof.missingInputs.length ? `${result}. Workflow still needs ${proof.missingInputs.join(" and ")}.` :
    `${result} with a text encoder and VAE. Generation can be checked separately.`;
}
async function checkComfyLoad(data) {
  if (state.running) return null;
  state.running = true;
  renderControls();
  try {
    return await rpc("checkComfyLoad", data);
  } finally {
    state.running = false;
    byId("progress-strip").hidden = true;
    renderControls();
  }
}
bind("probe-comfy", async () => {
  const path = state.source.path;
  const display = byId("comfy-match");
  display.dataset.path = path;
  display.hidden = false;
  display.textContent = "Checking the installed ComfyUI registry…";
  const proof = await rpc("comfyCoverage");
  if (path !== state.source?.path) return;
  display.textContent = proof.model ? `ComfyUI ${proof.comfyVersion} identifies ${proof.model}` :
    proof.status === "RequiresWeightValues" ? "This family requires a full loader check." :
    "The native denoiser registry found no match for these tensor shapes.";
});
byId("model-link").addEventListener("input", () => {
  onlineListing = null;
  set("online-status", "");
  byId("online-options").hidden = true;
});
byId("online-file").addEventListener("change", showOnlineFile);
byId("download-form").addEventListener("submit", async e => {
  e.preventDefault();
  const link = byId("model-link").value.trim();
  byId("find-online").disabled = true;
  byId("online-options").hidden = true;
  set("online-status", "Looking up model files…");
  try {
    const listing = await rpc("inspectOnline", { url: link });
    if (byId("model-link").value.trim() !== link) return;
    onlineListing = listing;
    byId("online-file").replaceChildren(...listing.files.map(file => {
      const label = listing.provider === "Civitai" ? `${file.name} · File ${file.id}` :
        file.id === file.name || file.shards > 1 ? file.name : file.id;
      const option = tag("option", label);
      option.value = file.id;
      return option;
    }));
    set("online-status", `${listing.provider} · Revision ${listing.revision.slice(0, 12)}`);
    if (listing.recommendedFileId) byId("online-file").value = listing.recommendedFileId;
    byId("online-options").hidden = false;
    showOnlineFile();
  } catch (error) {
    set("online-status", error.message);
  } finally {
    byId("find-online").disabled = false;
  }
});
bind("start-download", async () => {
  const file = selectedOnlineFile();
  if (!file) return;
  byId("download-dialog").close();
  await acquireModel("downloadModel", { url: onlineListing.url, fileId: file.id, name: file.name });
});
function selectedOnlineFile() {
  return onlineListing?.files.find(file => file.id === byId("online-file").value);
}
bind("reuse-download", async () => {
  const file = selectedOnlineFile();
  if (!file) return;
  byId("download-dialog").close();
  await acquireModel("matchOnlineModel", { url: onlineListing.url, fileId: file.id });
});
function showOnlineFile() {
  const file = selectedOnlineFile();
  if (!file) return;
  byId("reuse-download").hidden = file.shards !== 1 || !file.sha256;
  const handoff = byId("online-comfy");
  handoff.replaceChildren();
  handoff.hidden = !file.comfyUi;
  if (file.comfyUi) {
    const { loader, modelFolder, requiredFiles } = file.comfyUi;
    handoff.append(tag("p", `ComfyUI loader ${loader}. Model folder models/${modelFolder}.`, "secondary"));
    if (requiredFiles.length) {
      const requirements = tag("ul");
      for (const item of requiredFiles)
        requirements.append(tag("li", `${item.role} · models/${item.modelFolder}/${item.name}`, "secondary"));
      handoff.append(requirements);
    }
  }
  const summary = file.shards > 1 ? `${file.shards} shards merge into one model` : file.name;
  set("online-details", `${summary} · ${formatBytes(file.bytes)} to download` +
      (file.sha256 ? ` · SHA-256 ${file.sha256.slice(0, 12)}…` : ""));
}
async function acquireModel(command, data) {
  if (state.running) return;
  state.running = true;
  notice("");
  try {
    applyWorkspace(await rpc(command, data));
    view("workbench");
  } catch (error) {
    applyWorkspace(await rpc("ready"));
    notice(error.message);
  } finally {
    state.running = false;
    byId("progress-strip").hidden = true;
    renderControls();
  }
}
bind("choose-destination", async () => {
  state.destination = await rpc("chooseDestination");
  renderWorkbench();
  schedulePlan();
});
bind("choose-language-calibration", async () => {
  const chosen = await rpc("chooseLanguageCalibration");
  if (!chosen) return;
  state.languageCalibration = chosen;
  renderWorkbench();
  schedulePlan();
});
bind("clear-language-calibration", () => {
  state.languageCalibration = null;
  renderWorkbench();
  schedulePlan();
});
bind("import-workflow", async () => {
  const chosen = await rpc("importSampling");
  if (!chosen) return;
  byId("workload-width").value = chosen.workload.width;
  byId("workload-height").value = chosen.workload.height;
  fillSampling(chosen.workload.sampling, chosen.name);
  schedulePlan();
});
bind("exact-mode", () => setMode("exact"));
bind("gpu-fit-mode", () => setMode("fit"));
bind("budget-mode", () => setMode("budget"));
bind("use-suggestion", () => selectFormat(state.suggestion.target));
bind("clear-notice", () => notice(""));
bind("undo-intent", () => {
  if (!intentUndo) return;
  const old = intentUndo;
  intentUndo = null;
  restoreRequest({ ...old, destination: old.exportName, allowRequantization: old.requantize }, false);
  if (state.audioDetail && old.manualPins) state.pins = new Set(old.manualPins);
  byId("intent").focus();
  renderWorkbench();
  schedulePlan();
});
bind("reload-source", async () => { applyWorkspace(await rpc("reloadSource")); notice(""); });
bind("refresh-machine", loadWindowsInfo);
bind("copy-server-path", async () => { await rpc("copyServerPath"); set("server-path", "Executable path copied"); });
for (const [id, command] of [["explorer-integration", "setWindowsShell"], ["windows-notifications", "setWindowsNotifications"]]) {
  byId(id).addEventListener("change", async e => {
    const control = e.target;
    const next = control.checked;
    control.disabled = true;
    try { control.checked = await rpc(command, { enabled: next }); }
    catch (err) { control.checked = !next; notice(err.message); }
    finally { control.disabled = false; }
  });
}
bind("run", run);
bind("pause", () => rpc("cancel"));
bind("progress-pause", () => rpc("cancel"));
bind("show-tensors", () => { renderTensors(); byId("tensor-dialog").showModal(); byId("tensor-filter").focus(); });
bind("close-tensors", () => byId("tensor-dialog").close());
bind("pin-prefix", () => {
  state.pins.add(byId("tensor-filter").value.trim());
  renderPins();
  schedulePlan();
  byId("tensor-dialog").close();
});
bind("save-recipe", () => { byId("recipe-dialog").showModal(); byId("recipe-name").focus(); });
bind("close-recipe", () => byId("recipe-dialog").close());
byId("recipe-form").addEventListener("submit", async e => {
  e.preventDefault();
  const recipe = draft();
  if (!recipe.target) return notice("Choose a format or size limit first.");
  try {
    checkNvFp4Recipe(recipe);
    checkFp8Recipe(recipe);
    state.recipes = await rpc("saveRecipe", { name: byId("recipe-name").value, recipe });
    renderRecipes();
    byId("recipe-dialog").close();
    view("recipes");
  } catch (err) { byId("recipe-dialog").close(); notice(err.message); }
});
byId("intent-form").addEventListener("submit", e => {
  e.preventDefault();
  try { applyIntent(); } catch (err) { notice(err.message); }
});
byId("tensor-filter").addEventListener("input", renderTensors);
byId("audio-detail").addEventListener("change", () => {
  const control = byId("audio-detail");
  if (offersAudioDetail() && !state.running && !control.disabled && !audioConflict()) {
    state.audioDetail = control.checked;
    schedulePlan();
  } else renderAudioDetail();
});
byId("preserve-vae").addEventListener("change", () => {
  const control = byId("preserve-vae");
  if (offersVae() && !state.running && !control.disabled) {
    state.keepVae = control.checked;
    schedulePlan();
  } else renderVae();
});
byId("vae-rounding").addEventListener("change", () => {
  const control = byId("vae-rounding");
  if (offersVaeRounding() && !state.running && !control.disabled && ["standard", "guard", "adaptive"].includes(control.value)) {
    state.vaeRounding = control.value;
    schedulePlan();
  } else renderVae();
});
byId("exact-bf16").addEventListener("change", () => {
  const control = byId("exact-bf16");
  if (manualBf16() && supportsExactBf16() && !state.running && !control.disabled) {
    state.exactBf16 = control.checked;
    schedulePlan();
  } else renderExactBf16();
});
byId("fp8-compact").addEventListener("change", () => {
  if (!state.running && canRoundFp8Fallback()) {
    state.roundFp8FallbackToFp16 = byId("fp8-compact").checked;
    schedulePlan();
  } else renderFp8Compact();
});
byId("q8-small").addEventListener("change", () => {
  const control = byId("q8-small");
  if (!state.running && canRoundQ8Fallback()) {
    state.roundQ8FallbackToFp16 = control.checked;
    schedulePlan();
  } else renderQ8Fallback();
});
byId("bf16-vae").addEventListener("change", () => {
  const control = byId("bf16-vae");
  if (offersBf16Vae() && !state.running && !control.disabled) {
    state.bFloat16Vae = control.checked;
    schedulePlan();
  } else renderVae();
});
byId("destination-app").addEventListener("change", () => {
  renderOptions();
  if (state.mode === "budget") schedulePlan();
  else { renderVae(); renderPlanCompatibility(); }
});
byId("budget").addEventListener("input", e => { byId("budget-value").value = e.target.value; renderOptions(); schedulePlan(); });
byId("budget-value").addEventListener("input", e => { byId("budget").value = e.target.value; renderOptions(); schedulePlan(); });
for (const id of ["depth", "device", "export-name", "requantize", "cpu-threads", "gpu-devices", "vram-budget", "workload-width", "workload-height", "low-disk-fit"])
  byId(id).addEventListener("input", schedulePlan);
byId("float-matmul").addEventListener("input", () => {
  state.floatMatmulWeights = null;
  schedulePlan();
});
for (const id of Object.values(samplingControls)) byId(id).addEventListener("input", () => {
  byId("fit-workflow-name").hidden = true;
  schedulePlan();
});
for (const el of document.querySelectorAll(".nav"))
  el.addEventListener("click", () => view(el.dataset.view));
document.addEventListener("keydown", e => {
  if (byId("tiny-dialog").open) {
    if (e.ctrlKey && (e.key.toLowerCase() === "o" || e.key === "Enter")) e.preventDefault();
    return;
  }
  if (e.ctrlKey && e.key.toLowerCase() === "o" && !state.running) {
    e.preventDefault();
    openModel().catch(err => notice(err.message));
  } else if (e.ctrlKey && e.key === "Enter") {
    e.preventDefault();
    run();
  }
});
rpc("ready").then(applyWorkspace).catch(err => notice(err.message));
